package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.initModelOptimized.ProgramDecoder
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.runtime.TextSetup
import modelrt.runtime.DType
import modelrt.runtime.Model
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor as RtTensor
import modelrt.runtime.TensorSpec as RtSpec
import vektor.InteractionModel
import vektor.Seen
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import org.example.project.components.terminal.window.controller.modelLoaders.imported.PhotoInput
import org.example.project.components.terminal.window.controller.modelLoaders.imported.TextIn
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ONE_VECTOR
import org.example.project.components.terminal.window.controller.modelLoaders.imported.TextReader
import org.example.project.components.terminal.window.controller.console.logInternal
import java.io.File
import java.time.Instant
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import vektor.typeName
import vektor.tensorOf
import vektor.shape
import vektor.reading
import vektor.isFloat
import vektor.floats
import vektor.array
import java.nio.ByteOrder
import java.nio.ByteBuffer
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import ai.onnxruntime.OnnxJavaType

/**
 * A model on one of AmieConversion's native runtimes, as the app's models answer: an ExecuTorch program (initModelOptimized),
 * a CoreML model or an AOTInductor package (initModel, once convertModel made them). The numbers of a text go in and its
 * labels (config.json) come out with their scores; tensors go through [inputs], [outputs] and run(...).
 *
 * Its shapes were fixed when it was converted: an input of another size, a batch of two among them, is refused with the
 * size it takes. run(map) takes inputs by the names [inputs] gives (`input` for a .pte or a package, the model's own for
 * CoreML), and the one value of a single input under any name.
 */
class NativeModel internal constructor(
    val name: String,
    /** The model file it was loaded from: a .pte, an .mlpackage or an AOTInductor .pt2 */
    val file: File,
    /** Every file of it: a .pte and its .ptd, else [file] */
    val files: List<File>,
    /** What it was converted from, when initModelOptimized converted it */
    val source: ModelSource?,
    val options: OptimOptions?,
    internal val native: RuntimeModel,
    private val labels: Map<Int, String>,
    /** Where its tokenizer.json is looked for, when it takes text */
    private val homes: List<File> = emptyList(),
    /** Whether its weights are mapped from a file and not kept in memory: initModelBounded opened it ([BoundedPrograms]) */
    val bounded: Boolean = false,
) : InteractionModel {
    val id: Int = NativeSessions.nextId()
    val openedAt: Instant = Instant.now()
    private val closing = AtomicBoolean(false)
    private val fresh = AtomicBoolean(true)

    /** The files it runs, as [NativeSessions] knows it: one open model per program, whoever asks for it */
    val key: String = NativeSessions.keyOf(files, bounded)

    /** Whether this is the first time it is handed out (true once): what OrtScopes is told as `new`, as initModel's sessions are */
    internal fun handedOut(): Boolean = fresh.getAndSet(false)
    private val runCount = AtomicInteger()
    private val runningCount = AtomicInteger()
    private val runNanos = java.util.concurrent.atomic.AtomicLong()

    /** "executorch", "coreml" or "aoti" */
    val runtime: String get() = native.runtime
    val runs: Int get() = runCount.get()
    /** The runs going on, or the answers: a text is written in many runs, and between two of them it is still being written */
    val running: Int get() = maxOf(runningCount.get(), answers.get())
    private val answers = AtomicInteger()
    val runTimeMs: Long get() = runNanos.get() / 1_000_000
    val closed: Boolean get() = closing.get()

    private val nativeInputs: List<RtSpec> = native.inputs

    /**
     * The most tokens it reads at once, when it is a language model's ExecuTorch program ([GgufPrograms]): it takes tokens
     * and where each stands, any number up to that, and keeps their keys and values inside; null for any other
     */
    internal val reads: Int? = nativeInputs.takeIf { runtime == "executorch" && it.size == 2 && it.all { i -> i.dtype == DType.INT64 } }?.let { (tokens, places) ->
        tokens.shape?.takeIf { it.size == 2 && it[0] == 1L && it[1] > 1 && places.shape == listOf(it[1]) }?.get(1)?.toInt()
    }

    override val abilities: Set<String> get() =
        if (writes && ModelText.find(homes, "tokenizer.json") != null) setOf("run", "chat", "generate") else if (!takesText && PhotoInput.takes(inputs)) setOf("run", "image") else if (takesText && reader.finds) setOf("run", "find") else if (takesText && reader.fills) setOf("run", "fill") else setOf("run")

    override val inputs: List<TensorSpec> = if (reads == null) nativeInputs.map { TensorSpec(it.name, it.shape, typeOf(it.dtype)) }
        else listOf(TensorSpec("input_ids", listOf(1, -1), "int64"), TensorSpec("cache_position", listOf(-1), "int64"))

    override val outputs: List<TensorSpec> = native.outputs.map { TensorSpec(it.name, if (reads == null) it.shape else it.shape?.map { d -> if (d == reads.toLong()) -1 else d }, typeOf(it.dtype)) }

    /** Whether it writes text */
    private val writes: Boolean get() = reads != null || TextModel.isDecoder(inputs.map { it.name }, outputs, homes)

    /** Whether it takes text: one input is token ids (the names its conversion recorded) */
    val takesText: Boolean get() = ModelText.takesText(inputs.map { it.name })

    /** Reads text for it, its tokenizer opened at the first one */
    private val reader = TextReader(name, homes, { inputs }, { outputs })

    /** A decoder: its generation loop, made on its first text */
    private val generatorOnce = lazy {
        if (!writes) null
        else runCatching {
            // The record says how many it keeps; without one, as many as it reads and the next
            if (reads != null) TextSetup.hub(homes)?.let { TextModel(name, it, ProgramDecoder(ConvertedHome.read(file)?.options?.sequenceLength?.toInt() ?: (reads + 1), bounded) { given -> answered { native.forward(*given) } }) }
            else TextModel.hub(name, this, homes)
        }.onFailure { logInternal("initModel: '$name' is a decoder, but ${it.message}") }.getOrNull()
    }
    private val generator: TextModel? by generatorOnce

    override fun inference(text: String): List<String> {
        check(!closed) { "'$name' (#$id) was terminated; open the model again" }
        generator?.let { writer ->
            answers.incrementAndGet()
            try { return writer.inference(text) } finally { answers.decrementAndGet() }
        }
        if (takesText) return reader.inference(text, run = ::tensorsOf)
        PhotoInput.named(text, inputs)?.let { photo -> return see(photo)!!.answer }
        val input = inputs.singleOrNull()
        require(input?.type == "float32") { "$name takes ${inputs.joinToString { "${it.name} ${it.type} ${it.shape}" }}, not the numbers of a text; run(...) gives it tensors" }
        val values = run(ModelText.numbers(text, name)).reading { out ->
            out.values.first().let { scores -> if (scores.isFloat) scores.floats() else throw IllegalStateException("$name answers ${scores.typeName}, not scores") }
        }
        return ModelText.classScores(values, labels)
    }

    override fun see(file: File): Seen? {
        if (takesText || !PhotoInput.takes(inputs)) return null
        val out = run(PhotoInput.feeds(name, file, inputs, source?.file, homes))
        return Seen(out, PhotoInput.answer(out, labels))
    }

    override fun answer(text: String, about: String?, tokens: ((String) -> LongArray)?, embed: ((FloatArray) -> Unit)?): String? {
        if (about != null && embed != null) throw UnsupportedOperationException(ONE_VECTOR)
        if (about != null && (generator != null || !takesText)) throw UnsupportedOperationException("$name takes one text at a time")
        if (embed == null) return (if (generator == null && takesText) reader.inference(text, tokens, about, ::tensorsOf) else inference(text)).firstOrNull()
        if (generator != null || !takesText) throw UnsupportedOperationException("$name ${if (takesText) "writes text" else "takes no text"}, it has no vector of one")
        val vector = reader.vector(text, tokens, ::tensorsOf)
        embed(vector)
        return "vector of ${vector.size} numbers"
    }

    /** The model's tensors for a text in ids: padded with zeros (a mask of 0) to the length it was converted for, or cut there */
    private fun tensorsOf(text: TextIn): Map<String, OnnxTensor> = run(inputs.associate { spec ->
        val values = text.of(spec.name) ?: throw IllegalArgumentException("$name has an input '${spec.name}' that text can't fill")
        val shape = spec.shape?.takeIf { it.size == 2 } ?: listOf(1L, values.size.toLong())
        spec.name to tensorOf(ModelText.fitted(values, shape[1].toInt()), *shape.toLongArray())
    })

    override fun run(values: FloatArray): Map<String, OnnxTensor> = run(mapOf(single().name to values))

    override fun run(values: LongArray): Map<String, OnnxTensor> = run(mapOf(single().name to values))

    override fun run(feeds: Map<String, Any>): Map<String, OnnxTensor> {
        val byName = if (inputs.size == 1 && feeds.size == 1 && feeds.keys.single() != inputs.single().name) mapOf(inputs.single().name to feeds.values.single()) else feeds
        val unknown = byName.keys - inputs.map { it.name }.toSet()
        require(unknown.isEmpty()) { "$name has no input ${unknown.joinToString()}; it takes ${inputs.joinToString { it.name }}" }
        val missing = inputs.map { it.name }.filter { it !in byName }
        require(missing.isEmpty()) { "$name needs ${missing.joinToString()} too" }
        val tensors = ArrayList<RtTensor>()
        try {
            inputs.forEachIndexed { i, spec -> tensors += tensorOf(spec, nativeInputs[i], byName.getValue(spec.name)) }
            return answered {
                val out = native.forward(*tensors.toTypedArray())
                try {
                    out.mapIndexed { i, t ->
                        val outName = outputs.getOrNull(i)?.name ?: "output_$i"
                        outName to toTensor(t)
                    }.toMap()
                } finally {
                    out.forEach { it.close() }
                }
            }
        } finally {
            tensors.forEach { it.close() }
        }
    }

    override fun getStatus(): Any = buildMap {
        put("name", name)
        put("runtime", runtime)
        put("file", file.path)
        put("files", files.map { it.path })
        source?.let { put("source", it.file.path) }
        options?.let { put("backend", it.backend.cliName); put("dtype", it.dtype.cliName) }
        (native as? Model)?.let { putAll(it.details(bounded)) }
        put("trainable", false)
        put("text", takesText)
        put("inputs", inputs.map { "${it.name} ${it.type} ${it.shape}" })
        put("outputs", outputs.map { "${it.name} ${it.type} ${it.shape}" })
        put("labels", labels.toSortedMap().values.toList())
    }

    override fun close() {
        if (!closing.compareAndSet(false, true)) return
        if (generatorOnce.isInitialized()) runCatching { generator?.close() }
        NativeSessions.remove(this)
        // The runtime waits for a running call before it frees the model
        native.close()
        reader.close()
    }

    private fun single(): TensorSpec = inputs.singleOrNull() ?: throw IllegalArgumentException("$name takes ${inputs.size} inputs (${inputs.joinToString { it.name }}); run(mapOf(name to values)) gives each")

    private fun <T> answered(block: () -> T): T {
        check(!closed) { "'$name' (#$id) was terminated; open the model again" }
        runningCount.incrementAndGet()
        val begun = System.nanoTime()
        try {
            runCount.incrementAndGet()
            return block()
        } finally {
            runNanos.addAndGet(System.nanoTime() - begun)
            runningCount.decrementAndGet()
        }
    }

    /** [given] as the runtime's tensor for [spec]: its count must be the declared shape's, its type the input's */
    private fun tensorOf(spec: TensorSpec, value: RtSpec, given: Any): RtTensor {
        val (data, givenShape) = when (given) {
            is OnnxTensor -> given.array() to given.shape
            else -> given to null
        }
        val size = when (data) {
            is FloatArray -> data.size
            is DoubleArray -> data.size
            is LongArray -> data.size
            is IntArray -> data.size
            is ByteArray -> data.size
            else -> throw IllegalArgumentException("$name's ${spec.name} takes ${spec.type} values, not ${data.javaClass.simpleName}")
        }
        // A model that declares no shape takes the one it is given
        val shape = value.shape?.takeIf { reads == null }?.toLongArray() ?: givenShape?.toLongArray() ?: longArrayOf(size.toLong())
        val count = shape.fold(1L) { a, b -> a * b }
        require(size.toLong() == count && (givenShape == null || givenShape == shape.toList())) {
            "$name's ${spec.name} takes $count values in the shape ${shape.toList()}, fixed when it was converted, got ${givenShape ?: size}"
        }
        return when (value.dtype ?: DType.FLOAT32) {
            DType.FLOAT32 -> RtTensor.of(when (data) {
                is FloatArray -> data
                is DoubleArray -> FloatArray(data.size) { data[it].toFloat() }
                else -> throw IllegalArgumentException("$name's ${spec.name} takes float32 values, not ${data.javaClass.simpleName}")
            }, *shape)
            DType.INT64 -> RtTensor.of(when (data) {
                is LongArray -> data
                is IntArray -> LongArray(data.size) { data[it].toLong() }
                else -> throw IllegalArgumentException("$name's ${spec.name} takes int64 values, not ${data.javaClass.simpleName}")
            }, *shape)
            DType.INT32 -> RtTensor.of(when (data) {
                is IntArray -> data
                is LongArray -> IntArray(data.size) { data[it].toInt() }
                else -> throw IllegalArgumentException("$name's ${spec.name} takes int32 values, not ${data.javaClass.simpleName}")
            }, *shape)
            else -> throw IllegalArgumentException("$name's ${spec.name} is ${value.dtype}, which run(...) can't give it")
        }
    }

    companion object {
        private fun typeOf(dtype: DType?): String? = dtype?.let {
            when (it) {
                DType.FLOAT32 -> "float32"
                DType.FLOAT64 -> "float64"
                DType.FLOAT16 -> "float16"
                DType.BFLOAT16 -> "bfloat16"
                DType.INT64 -> "int64"
                DType.INT32 -> "int32"
                DType.INT16 -> "int16"
                DType.INT8 -> "int8"
                DType.UINT8 -> "uint8"
                DType.BOOL -> "bool"
            }
        }

        /** A tensor of AmieConversion's runtime copied out as ONNX Runtime's, which every model answers with */
        private fun toTensor(t: RtTensor): OnnxTensor {
            val bytes = t.toByteArray()
            val own = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes).rewind()
            return OnnxTensor.createTensor(OrtSessions.env, own, t.shape, when (t.dtype) {
                DType.FLOAT32 -> OnnxJavaType.FLOAT
                DType.FLOAT64 -> OnnxJavaType.DOUBLE
                else -> OnnxJavaType.valueOf(t.dtype.name)
            })
        }

        /** A runtime tensor's numbers as doubles, for comparing */
        internal fun doubles(t: RtTensor): DoubleArray = when (t.dtype) {
            DType.FLOAT32 -> t.toFloatArray().let { a -> DoubleArray(a.size) { a[it].toDouble() } }
            DType.FLOAT64 -> t.toDoubleArray()
            DType.INT64 -> t.toLongArray().let { a -> DoubleArray(a.size) { a[it].toDouble() } }
            DType.INT32 -> t.toIntArray().let { a -> DoubleArray(a.size) { a[it].toDouble() } }
            else -> throw IllegalStateException("an output of ${t.dtype} isn't compared")
        }
    }
}

/**
 * The NativeModels open now, as the Sessions tab lists them. A program is open once: initModelOptimized, or initModel on a
 * converted model, called again on the same files gets the model already open ([acquire]), as initModel gets a model's
 * one session, so a script run again, a loop or two scripts don't pile up programs in memory.
 */
object NativeSessions {
    private val ids = AtomicInteger()
    private val open = ConcurrentHashMap<Int, NativeModel>()

    val all: List<NativeModel> get() = open.values.sortedBy { it.id }

    internal fun nextId(): Int = ids.incrementAndGet()

    /** What a model on [files] is known by: their real paths, sizes and times, so a program converted again in their place is another; [bounded] is one of its own */
    internal fun keyOf(files: List<java.io.File>, bounded: Boolean = false): String =
        (if (bounded) "bounded|" else "") + files.joinToString("|") { "${runCatching { it.canonicalPath }.getOrDefault(it.absolutePath)}@${it.length()}:${it.lastModified()}" }

    /** The open model on [files], else the one [load] opens, listed from then on. Opening is one at a time, so two callers get one model */
    @Synchronized
    internal fun acquire(files: List<java.io.File>, bounded: Boolean = false, load: () -> NativeModel): NativeModel {
        val key = keyOf(files, bounded)
        open.values.firstOrNull { it.key == key && !it.closed }?.let { return it }
        return load().also { open[it.id] = it }
    }

    internal fun remove(model: NativeModel) { open.remove(model.id) }

    fun close(id: Int): Boolean = open[id]?.close() != null

    fun closeAll(): Int = all.onEach { it.close() }.size
}
