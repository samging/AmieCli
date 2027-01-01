package org.example.project.components.terminal.window.controller.modelLoaders

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemoryLayout
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.ADDRESS
import java.lang.foreign.ValueLayout.JAVA_FLOAT
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.lang.foreign.ValueLayout.JAVA_SHORT
import java.lang.invoke.MethodHandle
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * A run whose outputs stay on the GPU. ONNX Runtime's Java API brings every output back to normal memory, and takes it
 * from there again: a text model's keys and values made that trip at every word, which cost more than the model itself
 * (Gemma 3 270M: 69 tokens a second with it, 210 without). Its C API has the way around it (an IoBinding), and the
 * library is the one already loaded: this calls it there, over the handles the Java objects keep.
 *
 * A function of `OrtApi` is known by its place in it, which ONNX Runtime never changes (new ones go to the end).
 */
internal object OrtBinding {
    /** The GPU is one for all sessions: their runs, and giving back what one kept there, take turns */
    val turn = ReentrantLock()

    /** Where WebGPU keeps its tensors, in ONNX Runtime's words */
    private const val GPU = "WebGPU_Buffer"
    private const val CPU = "Cpu"

    private const val FLOAT = 1
    private const val FLOAT16 = 10
    private const val BFLOAT16 = 16

    private class Api(address: Long) {
        private val linker = Linker.nativeLinker()
        private val table = MemorySegment.ofAddress(address).reinterpret(ADDRESS.byteSize() * 141)

        private fun function(place: Long, descriptor: FunctionDescriptor): MethodHandle =
            linker.downcallHandle(table.getAtIndex(ADDRESS, place), descriptor)

        /** One that says how it went: a status, null when well */
        private fun tried(place: Long, vararg takes: MemoryLayout) = function(place, FunctionDescriptor.of(ADDRESS, *takes))
        private fun release(place: Long) = function(place, FunctionDescriptor.ofVoid(ADDRESS))

        val errorMessage = function(2, FunctionDescriptor.of(ADDRESS, ADDRESS))
        val tensorData = tried(51, ADDRESS, ADDRESS)
        val elementType = tried(60, ADDRESS, ADDRESS)
        val dimensionsCount = tried(61, ADDRESS, ADDRESS)
        val dimensions = tried(62, ADDRESS, ADDRESS, JAVA_LONG)
        val typeAndShape = tried(65, ADDRESS, ADDRESS)
        val createMemoryInfo = tried(68, ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS)
        val allocatorFree = tried(76, ADDRESS, ADDRESS)
        val defaultAllocator = tried(78, ADDRESS)
        val releaseStatus = release(93)
        val releaseValue = release(96)
        val releaseTypeAndShape = release(99)
        val runWithBinding = tried(133, ADDRESS, ADDRESS, ADDRESS)
        val createBinding = tried(134, ADDRESS, ADDRESS)
        val releaseBinding = release(135)
        val bindInput = tried(136, ADDRESS, ADDRESS, ADDRESS)
        val bindOutput = tried(138, ADDRESS, ADDRESS, ADDRESS)
        val boundValues = tried(140, ADDRESS, ADDRESS, ADDRESS, ADDRESS)

        /** Kept for the life of the app, as the library is */
        val onGpu = memory(GPU)
        val onCpu = memory(CPU)
        val allocator: MemorySegment = Arena.ofConfined().use { arena -> arena.out { call(defaultAllocator, it) } }

        // OrtDeviceAllocator and OrtMemTypeDefault, both 0, on the first device
        private fun memory(name: String): MemorySegment =
            Arena.ofConfined().use { arena -> arena.out { call(createMemoryInfo, arena.allocateFrom(name), 0, 0, 0, it) } }

        fun call(function: MethodHandle, vararg arguments: Any) {
            val status = function.invokeWithArguments(*arguments) as MemorySegment
            if (status.address() == 0L) return
            val message = (errorMessage.invokeWithArguments(status) as MemorySegment).reinterpret(Long.MAX_VALUE).getString(0)
            releaseStatus.invokeWithArguments(status)
            throw OrtException(message)
        }

        /** What [fill] writes into the pointer it is given */
        inline fun Arena.out(fill: (MemorySegment) -> Unit): MemorySegment = allocate(ADDRESS).also(fill).get(ADDRESS, 0)
    }

    private val opened: Result<Api> by lazy {
        runCatching { OrtSessions.env; Api(handle(Class.forName("ai.onnxruntime.OnnxRuntime"), "ortApiHandle", null)) }.onFailure {
            logInternal("ort: outputs can't be kept on the GPU with this ONNX Runtime (${it.message ?: it}); they are copied at every run", LogLevel.INTERNAL)
        }
    }

    /** Whether a run here is possible: false with an ONNX Runtime whose Java objects keep their handles another way */
    val available: Boolean get() = opened.isSuccess

    private fun handle(type: Class<*>, field: String, of: Any?): Long = type.getDeclaredField(field).apply { isAccessible = true }.getLong(of)

    private fun handle(session: OrtSession) = MemorySegment.ofAddress(handle(OrtSession::class.java, "nativeHandle", session))
    private fun handle(options: OrtSession.RunOptions) = MemorySegment.ofAddress(handle(OrtSession.RunOptions::class.java, "nativeHandle", options))
    private fun handle(tensor: OnnxTensor) = MemorySegment.ofAddress(handle(OnnxTensor::class.java.superclass, "nativeHandle", tensor))

    /** Outputs of a run, on the GPU until it is closed: once, whoever does it; [whenClosed] is told */
    class Kept internal constructor(private val values: Map<String, MemorySegment>, private val whenClosed: (Kept) -> Unit) : AutoCloseable {
        private val closed = AtomicBoolean()

        internal operator fun get(output: String): MemorySegment? {
            check(!closed.get()) { "what the run kept on the GPU is given back" }
            return values[output]
        }

        override fun close() {
            if (!closed.compareAndSet(false, true)) return
            turn.withLock { values.values.forEach { api.releaseValue.invokeWithArguments(it) } }
            whenClosed(this)
        }
    }

    /** What a run gave: [kept] on the GPU, and the [last] row of its scores when they were asked for */
    class Given(val kept: Kept, val last: FloatArray?) : AutoCloseable {
        override fun close() = kept.close()
    }

    private val api: Api get() = opened.getOrThrow()

    /**
     * Runs [session] on [feeds] and, for each input of [carried], the output of [past] it names. The outputs [keep] stay
     * on the GPU, or in normal memory without [gpu]; of [scores], an output of numbers, the last row comes back. An output in
     * neither isn't fetched
     */
    fun run(
        session: OrtSession, options: OrtSession.RunOptions, feeds: Map<String, OnnxTensor>, past: Kept?, carried: Map<String, String>,
        keep: Collection<String>, scores: String?, gpu: Boolean = true, whenClosed: (Kept) -> Unit = {},
    ): Given = Arena.ofConfined().use { arena ->
        with(api) {
            turn.withLock {
                val binding = arena.out { call(createBinding, handle(session), it) }
                try {
                    feeds.forEach { (name, tensor) -> call(bindInput, binding, arena.allocateFrom(name), handle(tensor)) }
                    if (past != null) carried.forEach { (name, output) -> past[output]?.let { call(bindInput, binding, arena.allocateFrom(name), it) } }
                    keep.forEach { call(bindOutput, binding, arena.allocateFrom(it), if (gpu) onGpu else onCpu) }
                    scores?.let { call(bindOutput, binding, arena.allocateFrom(it), onCpu) }
                    call(runWithBinding, handle(session), handle(options), binding)
                    // In the order they were bound in
                    val values = values(arena, binding)
                    val kept = Kept(keep.zip(values).toMap(), whenClosed)
                    try {
                        check(values.size == keep.size + (if (scores == null) 0 else 1)) { "ONNX Runtime gave ${values.size} outputs of ${keep.size}" }
                        val last = scores?.let { lastRow(arena, values.last()) }
                        Given(kept, last)
                    } catch (e: Throwable) {
                        kept.close()
                        throw e
                    } finally {
                        values.drop(keep.size).forEach { releaseValue.invokeWithArguments(it) }
                    }
                } finally {
                    releaseBinding.invokeWithArguments(binding)
                }
            }
        }
    }

    private fun Api.values(arena: Arena, binding: MemorySegment): List<MemorySegment> {
        val count = arena.allocate(JAVA_LONG)
        val list = arena.out { call(boundValues, binding, allocator, it, count) }
        if (list.address() == 0L) return emptyList()
        try {
            val all = list.reinterpret(ADDRESS.byteSize() * count.get(JAVA_LONG, 0))
            return List(count.get(JAVA_LONG, 0).toInt()) { all.getAtIndex(ADDRESS, it.toLong()) }
        } finally {
            call(allocatorFree, allocator, list)
        }
    }

    /** The last row of a tensor in normal memory: the next token's scores, in whichever float type the graph gives */
    private fun Api.lastRow(arena: Arena, value: MemorySegment): FloatArray {
        val info = arena.out { call(typeAndShape, value, it) }
        val type: Int
        val shape: LongArray
        try {
            type = arena.allocate(JAVA_INT).also { call(elementType, info, it) }.get(JAVA_INT, 0)
            val rank = arena.allocate(JAVA_LONG).also { call(dimensionsCount, info, it) }.get(JAVA_LONG, 0)
            shape = arena.allocate(JAVA_LONG, rank).also { call(dimensions, info, it, rank) }.toArray(JAVA_LONG)
        } finally {
            releaseTypeAndShape.invokeWithArguments(info)
        }
        val size = shape.last().toInt()
        val skipped = shape.fold(1L) { all, n -> all * n } - size
        val data = arena.out { call(tensorData, value, it) }
        fun <L : java.lang.foreign.ValueLayout> row(layout: L): MemorySegment = data.reinterpret((skipped + size) * layout.byteSize()).asSlice(skipped * layout.byteSize())
        return when (type) {
            FLOAT -> row(JAVA_FLOAT).toArray(JAVA_FLOAT)
            FLOAT16 -> row(JAVA_SHORT).toArray(JAVA_SHORT).let { half -> FloatArray(size) { java.lang.Float.float16ToFloat(half[it]) } }
            BFLOAT16 -> row(JAVA_SHORT).toArray(JAVA_SHORT).let { half -> FloatArray(size) { Float.fromBits(half[it].toInt() shl 16) } }
            else -> throw OrtException("scores of ONNX type $type can't be read")
        }
    }
}
