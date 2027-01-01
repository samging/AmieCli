package org.example.project.components.terminal.window.controller.modelLoaders.imported

import org.example.project.util.treeFiles
import ai.djl.inference.Predictor
import ai.djl.ndarray.NDArray
import ai.djl.ndarray.NDList
import ai.djl.ndarray.types.DataType
import ai.djl.ndarray.types.Shape
import ai.djl.repository.zoo.Criteria
import ai.djl.repository.zoo.ZooModel
import ai.djl.translate.NoBatchifyTranslator
import ai.djl.translate.TranslateException
import ai.djl.translate.TranslatorContext
import vektor.InteractionModel
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.modelLoaders.DjlTelemetry
import org.example.project.components.terminal.window.controller.util.ModelMemory
import java.io.File
import java.time.Instant
import java.util.concurrent.CancellationException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import vektor.typeName
import vektor.textTensor
import vektor.shape
import vektor.reading
import vektor.line
import vektor.isFloat
import vektor.floats
import vektor.array
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import ai.onnxruntime.OnnxJavaType

/** One input of a run: [name] null where the engine feeds by position (TorchScript), the values in [shape] */
internal class Feed(val name: String?, val data: Any, val shape: List<Long>)

internal class Feeds(val list: List<Feed>)

internal class Outputs(val byName: Map<String, OnnxTensor>)

/**
 * Turns the script's arrays into the engine's tensors and its answers into ONNX Runtime's, copied out of the run's own native
 * memory, which DJL frees when the run ends
 */
internal object FeedTranslator : NoBatchifyTranslator<Feeds, Outputs> {
    override fun processInput(ctx: TranslatorContext, input: Feeds): NDList {
        val manager = ctx.ndManager
        return NDList(input.list.map { feed ->
            val shape = Shape(*feed.shape.toLongArray())
            when (val data = feed.data) {
                is FloatArray -> manager.create(data, shape)
                is LongArray -> manager.create(data, shape)
                is IntArray -> manager.create(data, shape)
                is DoubleArray -> manager.create(data, shape)
                else -> throw IllegalArgumentException("a ${data.javaClass.simpleName} can't be a tensor; give a FloatArray, LongArray, IntArray or DoubleArray")
            }.also { array -> feed.name?.let { array.name = it } }
        })
    }

    override fun processOutput(ctx: TranslatorContext, list: NDList): Outputs =
        Outputs(list.withIndex().associate { (i, array) -> (array.name?.takeIf { it.isNotBlank() } ?: "output$i") to tensorOf(array) })

    private fun tensorOf(array: NDArray): OnnxTensor {
        val shape = array.shape.shape
        return when (array.dataType) {
            DataType.FLOAT32 -> tensorOf(array.toFloatArray(), shape, OnnxJavaType.FLOAT)
            DataType.FLOAT64 -> tensorOf(array.toDoubleArray(), shape, OnnxJavaType.DOUBLE)
            DataType.INT64 -> tensorOf(array.toLongArray(), shape, OnnxJavaType.INT64)
            DataType.INT32 -> tensorOf(array.toIntArray(), shape, OnnxJavaType.INT32)
            DataType.INT8 -> tensorOf(array.toByteArray(), shape, OnnxJavaType.INT8)
            DataType.UINT8 -> tensorOf(array.toByteArray(), shape, OnnxJavaType.UINT8)
            DataType.BOOLEAN -> tensorOf(array.toBooleanArray(), shape, OnnxJavaType.BOOL)
            DataType.STRING -> textTensor(array.toStringArray().toList(), shape)
            else -> tensorOf(array.toType(DataType.FLOAT32, false).toFloatArray(), shape, OnnxJavaType.FLOAT)
        }
    }

    private fun tensorOf(values: Any, shape: LongArray, type: OnnxJavaType) = OrtFeeds.tensor(values, shape, type)
}

/**
 * A TorchScript or TensorFlow model run by its DJL engine, with initModel's interface: [inference] takes text when a
 * `tokenizer.json` is next to it (or in a folder of [homes]) and answers `label:score` lines with the labels of its
 * `config.json`, else numbers separated by commas; [run] takes tensors. It holds the engine's model, one predictor and
 * the tokenizer, all native, which [close] gives back once the runs in flight are done. Listed on the Sessions tab
 * through [DjlSessions], where Terminate closes it.
 */
class DjlModel private constructor(
    val id: Int,
    val name: String,
    val format: ModelFormat,
    /** The file, or for a SavedModel its folder */
    val path: File,
    private val homes: List<File>,
    private val model: ZooModel<Feeds, Outputs>,
    private val predictor: Predictor<Feeds, Outputs>,
    /** Reads text for it, its tokenizer opened at the first one */
    private val reader: TextReader,
) : InteractionModel {
    val engine: String get() = format.engine
    val openedAt: Instant = Instant.now()

    private val labels: Map<Int, String> get() = reader.labels
    private val runningCount = AtomicInteger()
    private val runCount = AtomicInteger()
    private val runNanos = AtomicLong()
    private val closing = AtomicBoolean()
    private val released = AtomicBoolean()

    @Volatile private var inputSpecs: List<TensorSpec> = describe(true)
    @Volatile private var outputSpecs: List<TensorSpec> = describe(false)

    /** The runs going on, or the answers: a text is written in many runs, and between two of them it is still being written */
    val running: Int get() = maxOf(runningCount.get(), answers.get())
    private val answers = AtomicInteger()
    val runs: Int get() = runCount.get()
    val runTimeMs: Long get() = runNanos.get() / 1_000_000
    val closed: Boolean get() = closing.get()

    /** When it last answered; null before its first run */
    @Volatile var lastRunAt: Instant? = null
        private set

    /** What its files weigh: the file, or every file of the SavedModel folder */
    val bytes: Long by lazy { if (path.isFile) path.length() else path.treeFiles().sumOf { it.length() } }

    /** A decoder (named inputs with a KV cache or position_ids): its generation loop, made on its first text */
    private val generatorOnce = lazy {
        if (!TextModel.isDecoder(inputSpecs.map { it.name })) null
        else runCatching { TextModel.hub(name, this, homes) }.onFailure { logInternal("importModel: '$name' is a decoder, but ${it.message}") }.getOrNull()
    }
    private val generator: TextModel? by generatorOnce

    override val abilities: Set<String> get() = when {
        TextModel.isDecoder(inputSpecs.map { it.name }) && ModelText.find(homes, "tokenizer.json") != null -> setOf("run", "chat", "generate")
        reader.hasTokenizer && reader.finds -> setOf("run", "find")
        reader.hasTokenizer && reader.fills -> setOf("run", "fill")
        reader.hasTokenizer && labels.isNotEmpty() -> setOf("run", "classify")
        else -> setOf("run")
    }

    override val inputs: List<TensorSpec> get() = inputSpecs
    override val outputs: List<TensorSpec> get() = outputSpecs

    // TensorFlow says its signature as soon as it is loaded; TorchScript says nothing until a run, so nothing is asked
    private fun describe(input: Boolean): List<TensorSpec> {
        if (format != ModelFormat.TENSORFLOW) return emptyList()
        val described = runCatching { if (input) model.describeInput() else model.describeOutput() }.getOrNull() ?: return emptyList()
        return described.keys().mapIndexed { i, key -> TensorSpec(key, described.valueAt(i)?.shape?.toList(), null) }
    }

    override fun inference(text: String): List<String> = written(text) ?: answered(text, null)

    /** What a decoder writes after [text]; null for a model that isn't one */
    private fun written(text: String): List<String>? {
        check(!closed) { "'$name' (#$id) was terminated; open the model again" }
        val generator = generator ?: return null
        answers.incrementAndGet()
        try { return generator.inference(text) } finally { answers.decrementAndGet() }
    }

    override fun answer(text: String, about: String?, tokens: ((String) -> LongArray)?, embed: ((FloatArray) -> Unit)?): String? {
        if (about != null && embed != null) throw UnsupportedOperationException(ONE_VECTOR)
        if (about != null && (generator != null || !reader.hasTokenizer)) throw UnsupportedOperationException("$name takes one text at a time")
        if (embed == null) return (written(text) ?: answered(text, tokens, about)).firstOrNull()
        if (generator != null) throw UnsupportedOperationException("$name writes text, it has no vector of one")
        val vector = reader.vector(text, tokens, ::tensorsOf)
        embed(vector)
        return "vector of ${vector.size} numbers"
    }

    private fun answered(text: String, tokens: ((String) -> LongArray)?, about: String? = null): List<String> {
        val answer = if (reader.hasTokenizer || tokens != null) reader.inference(text, tokens, about, ::tensorsOf)
        else ModelText.numbers(text, name).let { numbers -> run(numbers).reading { out -> out.entries.first().let { (output, t) -> scoresOf(output, t) } } }
        logInternal("importModel: '$name' -> ${answer.take(10).joinToString()}${if (answer.size > 10) " …" else ""}")
        return answer
    }

    /** The model's tensors for a text in ids. TorchScript feeds by position: the ids and the mask, as a traced BERT takes them */
    private fun tensorsOf(text: TextIn): Map<String, OnnxTensor> {
        val shape = listOf(1L, text.ids.size.toLong())
        val known = inputSpecs
        return predict(if (known.isEmpty()) listOf(Feed(null, text.ids, shape), Feed(null, text.mask, shape))
        else known.mapIndexed { i, spec ->
            val values = text.of(spec.name) ?: if (format == ModelFormat.TORCHSCRIPT) listOf(text.ids, text.mask).getOrNull(i) else null
            Feed(if (format == ModelFormat.TORCHSCRIPT) null else spec.name, values ?: throw IllegalArgumentException("$name has an input '${spec.name}' that text can't fill; run(mapOf(…)) gives it tensors"), shape)
        })
    }

    private fun scoresOf(output: String, tensor: OnnxTensor): List<String> =
        if (tensor.shape.size <= 2 && tensor.isFloat) ModelText.classScores(tensor.floats(), labels) else listOf("$output ${tensor.line()}")

    override fun run(values: FloatArray): Map<String, OnnxTensor> = runOne(values, values.size)

    override fun run(values: LongArray): Map<String, OnnxTensor> = runOne(values, values.size)

    private fun runOne(values: Any, count: Int): Map<String, OnnxTensor> {
        val known = inputSpecs
        require(known.size <= 1) { "$name takes ${known.size} inputs (${known.joinToString { it.name }}); run(mapOf(\"name\" to values)) gives each its own" }
        val spec = known.firstOrNull()
        return predict(listOf(Feed(spec?.name, values, OrtFeeds.shapeFor(spec?.shape, count, "$name's input"))))
    }

    override fun run(feeds: Map<String, Any>): Map<String, OnnxTensor> {
        val known = inputSpecs
        if (known.isNotEmpty()) {
            val missing = known.map { it.name } - feeds.keys
            val unknown = feeds.keys - known.map { it.name }.toSet()
            require(missing.isEmpty() && unknown.isEmpty()) {
                "$name takes ${known.joinToString { it.toString() }}" + (if (missing.isEmpty()) "" else "; missing ${missing.joinToString()}") + (if (unknown.isEmpty()) "" else "; it has no ${unknown.joinToString()}")
            }
        }
        val ordered = if (known.isEmpty()) feeds.keys.toList() else known.map { it.name }
        return predict(ordered.map { key ->
            val spec = known.firstOrNull { it.name == key }
            when (val value = feeds.getValue(key)) {
                is OnnxTensor -> Feed(key, value.array(), value.shape)
                else -> Feed(key, value, OrtFeeds.shapeFor(spec?.shape, sizeOf(value, key), "$name's input $key"))
            }
        }.map { if (known.isEmpty()) Feed(null, it.data, it.shape) else it })
    }

    private fun sizeOf(value: Any, key: String): Int = when (value) {
        is FloatArray -> value.size
        is LongArray -> value.size
        is IntArray -> value.size
        is DoubleArray -> value.size
        else -> throw IllegalArgumentException("$key: a ${value.javaClass.simpleName} can't be a tensor; give a FloatArray, LongArray, IntArray, DoubleArray or tensorOf(values, shape)")
    }

    private fun predict(feeds: List<Feed>): Map<String, OnnxTensor> {
        check(!closed) { "'$name' (#$id) was terminated; open the model again" }
        runningCount.incrementAndGet()
        val begun = System.nanoTime()
        try {
            // After counting itself: a close that came first sees the run and waits for it, or this sees the close
            if (closed) throw CancellationException("'$name' (#$id) was closed; open the model again")
            val out = synchronized(predictor) { predictor.predict(Feeds(feeds)) }.byName
            if (format == ModelFormat.TORCHSCRIPT) {
                // What TorchScript takes and gives is known once it has run
                if (inputSpecs.isEmpty()) inputSpecs = feeds.mapIndexed { i, f -> TensorSpec(f.name ?: "input$i", f.shape, typeOf(f.data)) }
                outputSpecs = out.map { (output, t) -> TensorSpec(output, t.shape, t.typeName) }
            }
            return out
        } catch (e: TranslateException) {
            throw IllegalStateException("$engine could not run '$name': ${generateSequence<Throwable>(e) { it.cause }.mapNotNull { it.message }.distinct().joinToString(": ")}", e)
        } finally {
            runNanos.addAndGet(System.nanoTime() - begun)
            runCount.incrementAndGet()
            lastRunAt = Instant.now()
            runningCount.decrementAndGet()
            if (closed && runningCount.get() == 0) release()
        }
    }

    private fun typeOf(data: Any): String? = when (data) {
        is FloatArray -> "float32"
        is LongArray -> "int64"
        is IntArray -> "int32"
        is DoubleArray -> "float64"
        else -> null
    }

    override fun getStatus(): Any = mapOf(
        "name" to name,
        "format" to format.label,
        "engine" to engine,
        "path" to path.path,
        "trainable" to false,
        "session" to "#$id",
        "inputs" to inputSpecs.map { it.toString() },
        "outputs" to outputSpecs.map { it.toString() },
        "labels" to labels.toSortedMap().values.toList(),
        "text" to reader.hasTokenizer,
        "runs" to runs,
    )

    /** Gives back the engine's model, the predictor and the tokenizer once the runs in flight are done; a run past the wait does it when it ends */
    override fun close() {
        if (!closing.compareAndSet(false, true)) return
        if (generatorOnce.isInitialized()) runCatching { generator?.close() }
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
        var interrupted = false
        while (runningCount.get() > 0 && System.nanoTime() < deadline) {
            try {
                Thread.sleep(10)
            } catch (e: InterruptedException) {
                interrupted = true
            }
        }
        if (interrupted) Thread.currentThread().interrupt()
        if (runningCount.get() == 0) release()
        else logInternal("importModel: '$name' (#$id) still runs after the wait, it closes when that run ends")
        DjlSessions.remove(this)
        logInternal("importModel: '$name' (#$id) closed")
    }

    private fun release() {
        if (!released.compareAndSet(false, true)) return
        runCatching { predictor.close() }
        runCatching { model.close() }.onFailure { logInternal("importModel: '$name' could not be closed: ${it.message}", LogLevel.ERROR) }
        reader.close()
    }

    override fun toString(): String = "#$id $name ($engine) · ${if (running > 0) "running $running" else "idle"} · runs $runs"

    companion object {
        /**
         * Loads [path] with the engine of [format]: the natives come first, downloaded on the first use on this
         * machine. What fails on the way is given back, so nothing of it stays open
         */
        internal fun open(name: String, format: ModelFormat, path: File, homes: List<File>): DjlModel {
            val engine = requireNotNull(ModelEngines.djlEngine(format)) { "${format.label} is not run by a DJL engine" }
            ModelEngines.missing(format)?.let { throw IllegalStateException("'$name' is ${format.label}, refused: $it") }
            DjlTelemetry.optOut()
            ModelEngines.prepare(format)
            logInternal("importModel: opening '$name' (${format.label}) with $engine…")
            val began = System.nanoTime()
            val criteria = Criteria.builder()
                .setTypes(Feeds::class.java, Outputs::class.java)
                .optModelPath(path.toPath())
                .optEngine(engine)
                .optTranslator(FeedTranslator)
                .apply {
                    if (format == ModelFormat.TENSORFLOW) {
                        optOption("Tags", "serve")
                        optOption("SignatureDefKey", "serving_default")
                    }
                }
                .build()
            val (model, grew) = try {
                ModelMemory.measuring { criteria.loadModel() }
            } catch (e: Throwable) {
                if (e is Error && e !is UnsatisfiedLinkError && e !is NoClassDefFoundError) throw e
                throw IllegalStateException("'$name': ${ModelEngines.explain(format, e)}", e)
            }
            var predictor: Predictor<Feeds, Outputs>? = null
            try {
                predictor = model.newPredictor()
                return DjlModel(DjlSessions.nextId(), name, format, path, homes, model, predictor, TextReader(name, homes)).also {
                    ModelMemory.remember(it, grew, it.bytes)
                    DjlSessions.add(it)
                    logInternal("importModel: '$name' opened with $engine in ${(System.nanoTime() - began) / 1_000_000} ms as #${it.id}, " +
                        "${it.inputs.ifEmpty { null }?.joinToString() ?: "inputs known after the first run"}, labels ${it.labels.size}")
                }
            } catch (e: Throwable) {
                runCatching { predictor?.close() }
                runCatching { model.close() }
                throw e
            }
        }
    }
}

/** The open DJL models, for the Sessions tab and Terminate */
object DjlSessions {
    private val ids = AtomicInteger()
    private val open = ConcurrentHashMap<Int, DjlModel>()

    val all: List<DjlModel> get() = open.values.sortedBy { it.id }

    internal fun nextId(): Int = ids.incrementAndGet()

    internal fun add(model: DjlModel) { open[model.id] = model }

    internal fun remove(model: DjlModel) { open.remove(model.id) }

    fun close(id: Int): Boolean = open[id]?.close() != null

    fun closeAll(): Int = all.onEach { it.close() }.size
}
