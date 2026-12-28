package org.example.project.components.terminal.window.controller.modelLoaders.builderImplement

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.TensorInfo
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.integrations.amiePilot.Seen
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import org.example.project.components.terminal.window.controller.modelLoaders.imported.PhotoInput
import org.example.project.components.terminal.window.controller.modelLoaders.imported.TextIn
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ONE_VECTOR
import org.example.project.components.terminal.window.controller.modelLoaders.imported.TextReader
import org.example.project.components.terminal.window.controller.modelLoaders.modelProps
import java.io.File
import java.nio.FloatBuffer
import java.nio.file.Path
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

/**
 * A fixed, untrainable ONNX model with the same interface as initMod: inference(text), getStatus(), close().
 * Transformer models (an input_ids input) tokenize with the tokenizer.json next to the model;
 * a model with an image input takes the path of a photo; other models read the text as comma-separated numbers for a
 * [batch, n] float input.
 * Labels come from a Hugging Face config.json (id2label) next to the model when there is one. [homes] are where those
 * two files are looked for, nearest first: the model's folder, and for an imported repo its folder too, since a repo
 * keeps them at its top and the model in `onnx/`. Any ONNX model also answers tensors: [inputs], [outputs] and [run].
 */
class onnxModel(private val path: Path, homes: List<File> = emptyList()) : modelProps, InteractionModel {
    private val dir: File = path.toFile().absoluteFile.parentFile

    // Where it was asked to run when it was made: a model cancelled and opened again goes back there
    private val engine = Engine.current
    private val homes: List<File> = (listOf(dir) + homes).distinct()
    @Volatile private var managed: ManagedSession? = null

    /** Reads text for it, its tokenizer opened at the first one; null for a model that takes no token ids */
    @Volatile private var reader: TextReader? = null

    /** A decoder-only text model (a KV cache, or position_ids): its generation loop over this model's own session */
    @Volatile private var generator: TextModel? = null

    // A close waits for the texts in flight: the native tokenizer can't go from under one
    private val closing = ReentrantReadWriteLock()
    private val labels: Map<Int, String> by lazy { ModelText.labels(homes) }

    val name: String get() = path.toFile().nameWithoutExtension

    /** How a message names it: its folder's name when its file is a plain `model.onnx` in a repo's `onnx/` folder */
    private val shownName: String get() = ModelText.shownName(path.toFile())

    /** The session it answers through, null once it is closed */
    val ortSession: ManagedSession? get() = managed

    @Synchronized
    override fun load() {
        if (managed != null) return
        require(path.toFile().isFile) { "ONNX model not found: $path" }
        val session = Engine.with(engine) { OrtSessions.open("onnx:$name", path.toFile().absolutePath, engine.gpu) }
        // A decoder answers a text or a chat by generating, on this same session (not opened twice). One whose inputs
        // a generation loop can't fill (an input of its own) stays a model of tensors, as before
        val tokenizer = ModelText.find(homes, "tokenizer.json")
        if (generates(session) && tokenizer != null) {
            generator = try {
                TextModel.hub(shownName, session, homes)
            } catch (e: IllegalArgumentException) {
                logInternal("importModelOnnx: '$name' is a decoder, but ${e.message}")
                null
            } catch (e: Throwable) {
                session.cancel(); throw e
            }
        }
        if (generator == null && ModelText.takesText(session.inputNames)) {
            reader = TextReader(shownName, homes, { inputs }, { outputs })
            // It opens all the same: it answers tensors, and a text whose ids the caller gives
            if (tokenizer == null) logInternal("initMod: ${ModelText.noTokenizer(shownName, homes)}", LogLevel.INFO)
        }
        managed = session
        logInternal("importModelOnnx: '$name' read, ${session.inputNames} -> ${session.outputs.keys}, labels ${labels.size}")
    }

    private fun session(): ManagedSession {
        managed?.let { if (it.isCancelled) throw java.util.concurrent.CancellationException("'$name' session #${it.id} was cancelled; import the model again") else return it }
        load()
        return managed!!
    }

    /** A decoder: it takes input_ids with a KV cache (past_key_values.*) or position_ids, and gives logits */
    private fun generates(session: ManagedSession): Boolean = "input_ids" in session.inputNames &&
        session.inputNames.any { it.startsWith("past_key_values") || it == "position_ids" } && "decoder_input_ids" !in session.inputNames

    override val abilities: Set<String> get() = if (generator != null) setOf("run", "chat", "generate") else when {
        managed == null -> setOf("run")
        reader == null -> if (PhotoInput.takes(inputs)) setOf("run", "image") else setOf("run")
        reader!!.finds -> setOf("run", "find")
        reader!!.fills -> setOf("run", "fill")
        else -> setOf("run")
    }

    override fun inference(text: String): List<String> = closing.read {
        session()
        generator?.inference(text)?.also { logInternal("importModelOnnx: '$name' -> ${it.firstOrNull()?.take(80)}") } ?: answered(text)
    }

    override fun answer(text: String, about: String?, tokens: ((String) -> LongArray)?, embed: ((FloatArray) -> Unit)?): String? {
        if (about != null && embed != null) throw UnsupportedOperationException(ONE_VECTOR)
        if (embed == null) return closing.read {
            session()
            if (about != null && reader == null) throw UnsupportedOperationException("$shownName takes one text at a time")
            if (generator != null) inference(text) else answered(text, tokens, about)
        }.firstOrNull()
        val vector = closing.read {
            val session = session()
            val reader = reader ?: throw UnsupportedOperationException("$shownName ${if (generator != null) "writes text" else "takes no text"}, it has no vector of one")
            reader.vector(text, tokens) { tensorsOf(session, it) }
        }
        // Out of the lock: it is the caller's code, and may close the model
        embed(vector)
        return "vector of ${vector.size} numbers"
    }

    private fun answered(text: String, tokens: ((String) -> LongArray)? = null, about: String? = null): List<String> {
        val session = session()
        val reader = reader
        val res = when {
            reader != null && "decoder_input_ids" in session.inputNames -> seq2seq(session, reader, reader.read(text, tokens, about))
            reader != null -> reader.inference(text, tokens, about) { tensorsOf(session, it) }
            else -> photoInference(text) ?: vectorInference(session, text)
        }
        logInternal("importModelOnnx: '$name' -> ${res.take(10).joinToString()}${if (res.size > 10) " …" else ""}")
        return res
    }

    /** The model's tensors for a text in ids, each input in the length the session declares */
    private fun tensorsOf(session: ManagedSession, text: TextIn): List<Tensor> = runTensors(session.inputNames.associateWith { input ->
        val length = (session.inputs[input]?.info as? TensorInfo)?.shape?.getOrNull(1)?.toInt() ?: -1
        val values = ModelText.fitted(text.of(input) ?: throw IllegalArgumentException("$name has an input '$input' that text can't fill; run(mapOf(…)) gives it tensors"), length)
        values to listOf(1L, values.size.toLong())
    }, said = false).values.toList()

    /**
     * An encoder and decoder in ONE session (long-t5's export: input_ids and decoder_input_ids in, logits out): the
     * text's ids stay, the decoder's grow from `decoder_start_token_id` one greedy token a run, until the end token or
     * [SEQ2SEQ_TOKENS]. Without a cache each run reads it all again: simple, not fast
     */
    private fun seq2seq(session: ManagedSession, reader: TextReader, encoded: TextIn): List<String> {
        val config = ModelText.find(homes, "config.json")?.let { f -> runCatching { kotlinx.serialization.json.Json.parseToJsonElement(f.readText()) as kotlinx.serialization.json.JsonObject }.getOrNull() }
        fun id(key: String) = (config?.get(key) as? kotlinx.serialization.json.JsonPrimitive)?.content?.toLongOrNull()
        val start = id("decoder_start_token_id") ?: id("pad_token_id") ?: 0L
        val end = id("eos_token_id") ?: 1L
        // LongT5's transient-global attention reads the text in blocks: padded to a whole number of them, masked out
        val block = id("global_block_size")?.toInt()?.takeIf { it > 1 }
        val size = encoded.ids.size.let { n -> if (block == null || n % block == 0) n else n + block - n % block }
        val pad = id("pad_token_id") ?: 0L
        val ids = LongArray(size) { if (it < encoded.ids.size) encoded.ids[it] else pad }
        val mask = LongArray(size) { if (it < encoded.ids.size) encoded.mask[it] else 0L }
        val made = mutableListOf(start)
        repeat(SEQ2SEQ_TOKENS) {
            if (Thread.currentThread().isInterrupted) throw java.util.concurrent.CancellationException("the answer of $name was stopped")
            val feeds = LinkedHashMap<String, OnnxTensor>()
            try {
                session.inputNames.forEach { input ->
                    val values = when (input) {
                        "input_ids" -> ids
                        "attention_mask" -> mask
                        "decoder_input_ids" -> made.toLongArray()
                        "decoder_attention_mask" -> LongArray(made.size) { 1 }
                        else -> throw IllegalArgumentException("$name has an input '$input' that text can't fill; run(mapOf(…)) gives it tensors")
                    }
                    feeds[input] = OrtFeeds.tensor(values, longArrayOf(1, values.size.toLong()), OrtFeeds.declared(session.inputs, input), input)
                }
                session.run(feeds).use { result ->
                    val logits = ((result.get("logits").orElse(null) ?: result.get(0)) as OnnxTensor).floatBuffer
                    val vocab = logits.remaining() / made.size
                    logits.position(logits.position() + logits.remaining() - vocab)
                    var best = 0; var top = Float.NEGATIVE_INFINITY
                    for (i in 0 until vocab) { val v = logits.get(); if (v > top) { top = v; best = i } }
                    if (best.toLong() == end) return listOf(reader.decode(made.drop(1).toLongArray()).trim())
                    made += best.toLong()
                }
            } finally {
                feeds.values.forEach { it.close() }
            }
        }
        return listOf(reader.decode(made.drop(1).toLongArray()).trim())
    }

    /** The answer to the photo [text] names; null when this model takes none, or [text] is numbers */
    private fun photoInference(text: String): List<String>? = PhotoInput.named(text, inputs)?.let { see(it)?.answer }

    override fun see(file: File): Seen? {
        val specs = inputs
        if (reader != null || !PhotoInput.takes(specs)) return null
        val out = run(PhotoInput.feeds(shownName, file, specs, path.toFile(), homes))
        return Seen(out, PhotoInput.answer(out, labels))
    }

    private fun vectorInference(session: ManagedSession, text: String): List<String> {
        val (input, info) = session.inputs.entries.singleOrNull()
            ?: throw IllegalArgumentException("$name has inputs ${session.inputNames}; vector inference needs exactly one")
        val values = ModelText.numbers(text, name)
        val expected = (info.info as? TensorInfo)?.shape?.lastOrNull() ?: -1
        require(expected <= 0 || expected.toInt() == values.size) { "$name input '$input' takes $expected values, got ${values.size}" }
        OnnxTensor.createTensor(OrtSessions.env, arrayOf(values)).use { tensor ->
            session.run(mapOf(input to tensor)).use { result ->
                val out = result.mapNotNull { (n, v) -> (v as? OnnxTensor)?.let { tensorOf(n, it) } }
                // Its scores when it gives them; a classifier may name the class first, as a whole number
                out.firstOrNull { it.type.startsWith("float") && it.shape.size <= 2 }?.let { return ModelText.classScores(it.floats(), labels) }
                out.firstOrNull { it.type.startsWith("int") && it.shape.size <= 2 }?.let { ids -> return ids.longs().map { labels[it.toInt()] ?: it.toString() } }
                throw IllegalArgumentException("$name gives ${out.joinToString { "${it.name} ${it.shape}" }}, no scores of classes; run(values) gives them as they are")
            }
        }
    }

    override val inputs: List<TensorSpec> get() = session().inputs.map { (n, info) -> spec(n, info.info) }

    override val outputs: List<TensorSpec> get() = session().outputs.map { (n, info) -> spec(n, info.info) }

    private fun spec(name: String, info: Any): TensorSpec = (info as? TensorInfo)
        ?.let { TensorSpec(name, it.shape.toList(), typeWord(it.type)) } ?: TensorSpec(name, null, info.toString())

    override fun run(values: FloatArray): Map<String, Tensor> = closing.read { runOne(values, values.size) }

    override fun run(values: LongArray): Map<String, Tensor> = closing.read { runOne(values, values.size) }

    private fun runOne(values: Any, count: Int): Map<String, Tensor> {
        val specs = inputs
        val spec = specs.singleOrNull() ?: throw IllegalArgumentException("$name takes ${specs.size} inputs (${specs.joinToString { it.name }}); run(mapOf(\"name\" to values)) gives each its own")
        return runTensors(mapOf(spec.name to (values to Tensor.shapeFor(spec.shape, count, "$name's input ${spec.name}"))))
    }

    override fun run(feeds: Map<String, Any>): Map<String, Tensor> = closing.read {
        val specs = inputs
        val missing = specs.map { it.name } - feeds.keys
        val unknown = feeds.keys - specs.map { it.name }.toSet()
        require(missing.isEmpty() && unknown.isEmpty()) {
            "$name takes ${specs.joinToString { it.toString() }}" + (if (missing.isEmpty()) "" else "; missing ${missing.joinToString()}") + (if (unknown.isEmpty()) "" else "; it has no ${unknown.joinToString()}")
        }
        runTensors(specs.associate { spec ->
            spec.name to when (val value = feeds.getValue(spec.name)) {
                is Tensor -> value.data to value.shape
                is FloatArray -> value to Tensor.shapeFor(spec.shape, value.size, "$name's input ${spec.name}")
                is LongArray -> value to Tensor.shapeFor(spec.shape, value.size, "$name's input ${spec.name}")
                is IntArray -> value to Tensor.shapeFor(spec.shape, value.size, "$name's input ${spec.name}")
                is DoubleArray -> value to Tensor.shapeFor(spec.shape, value.size, "$name's input ${spec.name}")
                else -> throw IllegalArgumentException("${spec.name}: a ${value.javaClass.simpleName} can't be a tensor; give a FloatArray, LongArray, IntArray, DoubleArray or Tensor.of(values, shape)")
            }
        })
    }

    // Each feed is its values and the shape they go in; every output comes back as arrays, nothing native kept
    private fun runTensors(feeds: Map<String, Pair<Any, List<Long>>>, said: Boolean = true): Map<String, Tensor> {
        val session = session()
        val tensors = LinkedHashMap<String, OnnxTensor>()
        try {
            feeds.forEach { (input, value) ->
                val (data, shape) = value
                val dims = shape.toLongArray()
                // In the type the session declares: a float given to a float16 input is converted, not refused
                tensors[input] = OrtFeeds.tensor(data, dims, OrtFeeds.declared(session.inputs, input), input)
            }
            session.run(tensors).use { result ->
                val out = LinkedHashMap<String, Tensor>()
                result.forEach { (output, value) ->
                    val tensor = value as? OnnxTensor
                    out[output] = if (tensor == null) Tensor(output, emptyList(), "other", arrayOf(value.value.toString()))
                    else tensorOf(output, tensor)
                }
                if (said) logInternal("importModelOnnx: '$name' ran on ${feeds.keys.joinToString()} -> ${out.keys.joinToString()}")
                return out
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    private fun tensorOf(name: String, tensor: OnnxTensor): Tensor {
        val info = tensor.info
        val shape = info.shape.toList()
        return when (info.type) {
            // float16 and bfloat16 come back as float32: ONNX Runtime's getFloatBuffer upcasts them
            OnnxJavaType.FLOAT, OnnxJavaType.FLOAT16, OnnxJavaType.BFLOAT16 -> Tensor(name, shape, "float32", tensor.floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } })
            OnnxJavaType.DOUBLE -> Tensor(name, shape, "float64", tensor.doubleBuffer.let { b -> DoubleArray(b.remaining()).also { b.get(it) } })
            OnnxJavaType.INT64 -> Tensor(name, shape, "int64", tensor.longBuffer.let { b -> LongArray(b.remaining()).also { b.get(it) } })
            OnnxJavaType.INT32 -> Tensor(name, shape, "int32", tensor.intBuffer.let { b -> IntArray(b.remaining()).also { b.get(it) } })
            OnnxJavaType.INT8, OnnxJavaType.UINT8 -> Tensor(name, shape, typeWord(info.type), tensor.byteBuffer.let { b -> ByteArray(b.remaining()).also { b.get(it) } })
            else -> Tensor(name, shape, typeWord(info.type), arrayOf(tensor.value.toString()))
        }
    }

    private fun typeWord(type: OnnxJavaType): String = when (type) {
        OnnxJavaType.FLOAT -> "float32"
        OnnxJavaType.DOUBLE -> "float64"
        OnnxJavaType.FLOAT16 -> "float16"
        OnnxJavaType.BFLOAT16 -> "bfloat16"
        OnnxJavaType.INT64 -> "int64"
        OnnxJavaType.INT32 -> "int32"
        OnnxJavaType.INT16 -> "int16"
        OnnxJavaType.INT8 -> "int8"
        OnnxJavaType.UINT8 -> "uint8"
        OnnxJavaType.BOOL -> "bool"
        OnnxJavaType.STRING -> "string"
        else -> type.name.lowercase()
    }

    override fun getStatus(): Any {
        val session = session()
        return mapOf(
            "name" to name,
            "path" to path.toString(),
            "trainable" to false,
            "session" to "#${session.id}",
            "inputs" to session.inputs.mapValues { it.value.info.toString() },
            "outputs" to session.outputs.mapValues { it.value.info.toString() },
            "labels" to labels.toSortedMap().values.toList(),
            "producer" to runCatching { session.metadata.producerName }.getOrNull(),
            "text" to (reader?.hasTokenizer == true || generator != null),
            "generates" to (generator != null),
        )
    }

    @Synchronized
    override fun close() {
        managed?.cancel()
        closing.write {
            generator?.close()
            generator = null
            managed = null
            reader?.close()
            reader = null
        }
    }
}

/** How many tokens a one-session encoder and decoder writes at most */
private const val SEQ2SEQ_TOKENS = 64

// importModelOnnx's and importModel's way in; an unreadable path surfaces when the session is opened
fun openOnnxModel(path: Path, homes: List<File> = emptyList()): onnxModel = onnxModel(path, homes).also {
    try {
        it.load()
    } catch (e: Exception) {
        logInternal("importModelOnnx: ${e.message}", LogLevel.ERROR)
        throw e
    }
}
