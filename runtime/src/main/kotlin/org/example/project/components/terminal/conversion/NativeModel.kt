package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.window.controller.runtime.TextModel
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import modelrt.runtime.DType
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor as RtTensor
import modelrt.runtime.TensorSpec as RtSpec
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.integrations.amiePilot.Seen
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import org.example.project.components.terminal.window.controller.modelLoaders.imported.PhotoInput
import org.example.project.components.terminal.window.controller.console.logInternal
import java.io.File
import java.time.Instant
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * A model on one of AmieConversion's native runtimes, as the app's models answer: an ExecuTorch program (initModOptim),
 * a CoreML model or an AOTInductor package (initMod, once convertMod made them). The numbers of a text go in and its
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
    /** What it was converted from, when initModOptim converted it */
    val source: ModelSource?,
    val options: OptimOptions?,
    internal val native: RuntimeModel,
    private val labels: Map<Int, String>,
    /** Where its tokenizer.json is looked for, when it takes text */
    private val homes: List<File> = emptyList(),
) : InteractionModel {
    val id: Int = NativeSessions.nextId()
    val openedAt: Instant = Instant.now()
    private val closing = AtomicBoolean(false)
    private val fresh = AtomicBoolean(true)

    /** The files it runs, as [NativeSessions] knows it: one open model per program, whoever asks for it */
    val key: String = NativeSessions.keyOf(files)

    /** Whether this is the first time it is handed out (true once): what OrtScopes is told as `new`, as initMod's sessions are */
    internal fun handedOut(): Boolean = fresh.getAndSet(false)
    private val runCount = AtomicInteger()
    private val runningCount = AtomicInteger()
    private val runNanos = java.util.concurrent.atomic.AtomicLong()

    /** "executorch", "coreml" or "aoti" */
    val runtime: String get() = native.runtime
    val runs: Int get() = runCount.get()
    val running: Int get() = runningCount.get()
    val runTimeMs: Long get() = runNanos.get() / 1_000_000
    val closed: Boolean get() = closing.get()

    private val nativeInputs: List<RtSpec> = native.inputs

    override val abilities: Set<String> get() =
        if (TextModel.isDecoder(inputs.map { it.name }) && ModelText.find(homes, "tokenizer.json") != null) setOf("run", "chat", "generate") else if (!takesText && PhotoInput.takes(inputs)) setOf("run", "image") else setOf("run")

    override val inputs: List<TensorSpec> = nativeInputs.map { TensorSpec(it.name, it.shape, typeOf(it.dtype)) }

    override val outputs: List<TensorSpec> = native.outputs.map { TensorSpec(it.name, it.shape, typeOf(it.dtype)) }

    /** Whether it takes text: one input is token ids (the names its conversion recorded) */
    val takesText: Boolean get() = ModelText.takesText(inputs.map { it.name })

    private val tokenizerOnce = lazy { if (takesText) ModelText.tokenizer(homes) else null }
    private val tokenizer: HuggingFaceTokenizer? by tokenizerOnce

    /** A decoder (named inputs with a KV cache or position_ids): its generation loop, made on its first text */
    private val generatorOnce = lazy {
        if (!TextModel.isDecoder(inputs.map { it.name })) null
        else runCatching { TextModel.hub(name, this, homes) }.onFailure { logInternal("initMod: '$name' is a decoder, but ${it.message}") }.getOrNull()
    }
    private val generator: TextModel? by generatorOnce

    override fun inference(text: String): List<String> {
        generator?.let { return it.inference(text) }
        if (takesText) return textInference(text)
        PhotoInput.named(text, inputs)?.let { photo -> return see(photo)!!.answer }
        val input = inputs.singleOrNull()
        require(input?.type == "float32") { "$name takes ${inputs.joinToString { "${it.name} ${it.type} ${it.shape}" }}, not the numbers of a text; run(...) gives it tensors" }
        val scores = run(ModelText.numbers(text, name)).values.first()
        val values = when (val data = scores.data) {
            is FloatArray -> data
            is DoubleArray -> FloatArray(data.size) { data[it].toFloat() }
            else -> throw IllegalStateException("$name answers ${scores.type}, not scores")
        }
        return ModelText.classScores(values, labels)
    }

    override fun see(file: File): Seen? {
        if (takesText || !PhotoInput.takes(inputs)) return null
        val out = run(PhotoInput.feeds(name, file, inputs, source?.file, homes))
        return Seen(out, PhotoInput.answer(out, labels))
    }

    /**
     * [text] tokenized and given to its inputs (ids, mask, token types), padded with zeros (a mask of 0) to the length it
     * was converted for, or cut there; answered as initMod's ONNX models answer a text: one label, a label per token, or
     * the shape of the hidden state when it has no labels
     */
    private fun textInference(text: String): List<String> {
        val tokenizer = tokenizer ?: throw IllegalArgumentException(ModelText.noTokenizer(name, homes))
        val encoded = tokenizer.encode(text)
        var length = encoded.ids.size
        val feeds = inputs.associate { spec ->
            val values = ModelText.textInput(spec.name, encoded) ?: throw IllegalArgumentException("$name has an input '${spec.name}' that text can't fill")
            val shape = spec.shape?.takeIf { it.size == 2 } ?: listOf(1L, values.size.toLong())
            val size = shape[1].toInt()
            length = minOf(length, size)
            spec.name to Tensor(spec.name, shape, "int64", LongArray(size) { if (it < values.size) values[it] else 0L })
        }
        val out = run(feeds).values.first()
        val values = when (val data = out.data) {
            is FloatArray -> data
            is DoubleArray -> FloatArray(data.size) { data[it].toFloat() }
            else -> return listOf(out.toString())
        }
        return when (out.shape.size) {
            // [1, tokens, width]: a row per place, the text's first ones
            3 -> {
                val width = out.shape[2].toInt()
                if (labels.isEmpty()) listOf("hidden state [1, $length, $width]")
                else (0 until length).map { i ->
                    val row = values.copyOfRange(i * width, (i + 1) * width)
                    "${encoded.tokens[i]}:${labels[ModelText.argmax(row)] ?: ModelText.argmax(row)}"
                }
            }
            2 -> ModelText.classScores(values, labels)
            else -> listOf("output ${out.shape}")
        }
    }

    override fun run(values: FloatArray): Map<String, Tensor> = run(mapOf(single().name to values))

    override fun run(values: LongArray): Map<String, Tensor> = run(mapOf(single().name to values))

    override fun run(feeds: Map<String, Any>): Map<String, Tensor> {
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
                        outName to toTensor(outName, t)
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
        if (tokenizerOnce.isInitialized()) runCatching { tokenizer?.close() }
    }

    private fun single(): TensorSpec = inputs.singleOrNull() ?: throw IllegalArgumentException("$name takes ${inputs.size} inputs (${inputs.joinToString { it.name }}); run(mapOf(name to values)) gives each")

    private fun <T> answered(block: () -> T): T {
        check(!closed) { "'$name' is closed; open it again" }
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
            is Tensor -> given.data to given.shape
            else -> given to null
        }
        val size = when (data) {
            is FloatArray -> data.size
            is DoubleArray -> data.size
            is LongArray -> data.size
            is IntArray -> data.size
            else -> throw IllegalArgumentException("$name's ${spec.name} takes ${spec.type} values, not ${data.javaClass.simpleName}")
        }
        // A model that declares no shape takes the one it is given
        val shape = value.shape?.toLongArray() ?: givenShape?.toLongArray() ?: longArrayOf(size.toLong())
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

        /** A runtime tensor copied out as the app's [Tensor] */
        private fun toTensor(name: String, t: RtTensor): Tensor {
            val shape = t.shape.toList()
            return when (t.dtype) {
                DType.FLOAT32 -> Tensor(name, shape, "float32", t.toFloatArray())
                DType.FLOAT64 -> Tensor(name, shape, "float64", t.toDoubleArray())
                DType.INT64 -> Tensor(name, shape, "int64", t.toLongArray())
                DType.INT32 -> Tensor(name, shape, "int32", t.toIntArray())
                else -> throw IllegalStateException("an output of ${t.dtype} isn't read here")
            }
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
 * The NativeModels open now, as the Sessions tab lists them. A program is open once: initModOptim, or initMod on a
 * converted model, called again on the same files gets the model already open ([acquire]), as initMod gets a model's
 * one session, so a script run again, a loop or two scripts don't pile up programs in memory.
 */
object NativeSessions {
    private val ids = AtomicInteger()
    private val open = ConcurrentHashMap<Int, NativeModel>()

    val all: List<NativeModel> get() = open.values.sortedBy { it.id }

    internal fun nextId(): Int = ids.incrementAndGet()

    /** What a model on [files] is known by: their real paths, sizes and times, so a program converted again in their place is another */
    internal fun keyOf(files: List<java.io.File>): String =
        files.joinToString("|") { "${runCatching { it.canonicalPath }.getOrDefault(it.absolutePath)}@${it.length()}:${it.lastModified()}" }

    /** The open model on [files], else the one [load] opens, listed from then on. Opening is one at a time, so two callers get one model */
    @Synchronized
    internal fun acquire(files: List<java.io.File>, load: () -> NativeModel): NativeModel {
        val key = keyOf(files)
        open.values.firstOrNull { it.key == key && !it.closed }?.let { return it }
        return load().also { open[it.id] = it }
    }

    internal fun remove(model: NativeModel) { open.remove(model.id) }

    fun close(id: Int): Boolean = open[id]?.close() != null

    fun closeAll(): Int = all.onEach { it.close() }.size
}
