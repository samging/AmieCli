package org.example.project.components.terminal.window.controller.runtime

import org.example.project.components.terminal.window.controller.util.HoldsMemory
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.OnnxLastScores
import org.example.project.components.terminal.window.controller.modelLoaders.OrtBinding
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import java.io.File
import java.util.concurrent.CancellationException
import kotlin.math.exp
import kotlin.random.Random
import org.example.project.amp.ModelFolders
import vektor.tensorOf
import vektor.floats
import vektor.reading
import vektor.shape
import org.example.project.components.terminal.conversion.NativeModel
import ai.onnxruntime.OnnxValue

/**
 * The text generation models of AMP/models/text/<name>: ONNX Runtime GenAI exports (a genai_config.json, a decoder
 * and a tokenizer.json), run on the app's own ONNX Runtime. initModel("name") opens one as any other model, so it is
 * in the Still open list, counted in a run's memory, ended by Terminate and by the ortClosable block around it.
 */
object TextModels {
    /** AMP/models/text, the one owner of the path being ModelFolders */
    val dir: File get() = ModelFolders.amp.text

    fun folder(name: String): File = File(dir, name.replace(Regex("""[^A-Za-z0-9._-]"""), "_"))

    fun has(name: String): Boolean = File(folder(name), "genai_config.json").isFile

    fun names(): List<String> = dir.listFiles().orEmpty().filter { has(it.name) }.map { it.name }.sorted()

    /**
     * How many tokens of a prompt one run of a model reads at most. A run gives a row of logits for every token it reads
     * (151936 floats a token for a Qwen), so a long prompt read in one run took gigabytes for the one row the answer
     * needs. A test sets it to see that the size of the parts changes nothing of the answer.
     */
    internal var promptChunk = 128

    /** Opens the model, which loads its weights: the console says so while it does, as a live line, and how long it took */
    fun open(name: String): TextModel {
        logInternal("text model $name: loading…")
        val began = System.nanoTime()
        return TextModel(name, folder(name)).also { logInternal("text model $name: loaded in ${(System.nanoTime() - began) / 1_000_000} ms") }
    }
}

/**
 * What a text model runs, one step at a time: [step] reads tokens at a position into what it keeps (its KV cache) and
 * gives the logits of the last of them. The chat format, the sampling and the tokenizer are [TextModel]'s, the same
 * whatever runs under them: ONNX Runtime ([OrtDecoder], the GenAI export as it is) or ExecuTorch (a program with its
 * cache inside, from initModelOptimized)
 */
interface Decoder : AutoCloseable {
    /** "onnxruntime", "executorch" */
    val runtime: String

    /** How many tokens it keeps at most, prompt and answer; null when nothing fixes it */
    val capacity: Int?

    /** How many steps it ran */
    val runs: Int

    /** What getStatus() says of how it runs, beside the above: an ExecuTorch program's threads, and whether it is bounded */
    val details: Map<String, Any> get() = emptyMap()

    /** Reads [tokens], the first at [position], and returns the next token's logits after the last of them */
    fun step(tokens: LongArray, position: Int): FloatArray

    /** Reads [tokens] as [step] does when more of the prompt follows: nobody asks what comes after them */
    fun skim(tokens: LongArray, position: Int) { step(tokens, position) }

    /** How many tokens of a prompt it reads at once at most */
    val stride: Int get() = TextModels.promptChunk

    /** Forgets what it read: the next step starts a new text at position 0 */
    fun reset()
}

/** One that writes another text of a whole one (T5): [read] takes that text, then [step] writes from the token [start] on */
internal interface Rewriter : Decoder {
    val start: Long

    /** The most tokens it reads; [capacity] is what it writes */
    val longest: Int

    fun read(tokens: LongArray)
}

/**
 * A decoder on ONNX Runtime: a GenAI export, or any decoder-only ONNX export of the Hub (onnx-community's, Xenova's,
 * optimum's). Its keys and values (`present.*`) come back from each run and are handed to the next as
 * `past_key_values.*`, in the type the graph declares (float16 for a q4f16 export, Phi-3's GenAI builds). What it fills
 * is what the graph takes: `input_ids`, and when it has them `attention_mask`, `position_ids`, `cache_position` and a
 * merged decoder's `use_cache_branch`. A graph with no cache inputs is given the whole text again at every step.
 * On the GPU they stay there from run to run ([OrtBinding]), and only the last token's scores are made when the graph
 * can ([OnnxLastScores]). [owns] says whether closing it closes [session]: an imported model shares its own session with it
 */
internal class OrtDecoder(private val name: String, private val session: ManagedSession, private val owns: Boolean = true) : Decoder, HoldsMemory {
    override val holders: List<Any> get() = listOf(session)
    constructor(name: String, dir: File, decoderConfig: kotlinx.serialization.json.JsonObject) :
        this(name, OrtSessions.open("module:$name", File(dir, decoderConfig.getValue("filename").jsonPrimitive.content).path, Engine.current.gpu))

    // What the graph says of itself: the size of a layer's kept keys and values, and which inputs it wants
    private val layers = session.inputNames.filter { it.startsWith("past_key_values") || it.startsWith("past.") }
    private val known = setOf("input_ids", "attention_mask", "position_ids", "cache_position", "use_cache_branch")
    private var previous: OrtSession.Result? = null

    // The same on the GPU, each cache input with the output of the run before that it takes
    private val carried = layers.associateWith(::presentOf).filterValues { it in session.outputs }
    private val staysOnGpu = session.gpu && layers.isNotEmpty() && carried.size == layers.size && OrtBinding.available
    private var kept: OrtBinding.Kept? = null
    private val scores: String = if ("logits" in session.outputs) "logits" else session.outputs.keys.first()

    /** What was read so far: a decoder that reads it all again each step runs it whole */
    private var history = LongArray(0)

    init {
        val unknown = session.inputNames.filter { it !in known && it !in layers }
        require("input_ids" in session.inputNames && unknown.isEmpty()) {
            "$name can't be run as a text generator: " + (if ("input_ids" !in session.inputNames) "it takes no input_ids" else "it takes ${unknown.joinToString()}, which a text can't fill") +
                "; run(mapOf(…)) gives it tensors"
        }
    }

    override val runtime = "onnxruntime"
    override val capacity: Int? = null
    override val runs: Int get() = session.runs

    private fun type(input: String) = OrtFeeds.declared(session.inputs, input)

    /**
     * Whether each step reads the whole text again with an empty cache: a graph with no cache inputs, or one whose
     * cache can't be fed back. Some exports (onnx-community's Llama-3.2-1B-Instruct-q4f16) give two lengths the same
     * name, so ONNX Runtime fails once a past is fed ("Shape mismatch attempting to re-use buffer {1,1,2048} !=
     * {1,2,2048}") and runs only while the cache is empty; such a decoder turns to this on that failure, once
     */
    private var again = layers.isEmpty()

    override fun step(tokens: LongArray, position: Int): FloatArray = read(tokens, position, scored = true)!!

    override fun skim(tokens: LongArray, position: Int) { read(tokens, position, scored = false) }

    // A GPU reads a long run at once faster than two short ones, as long as it doesn't make the scores of all of it
    override val stride: Int get() = if (staysOnGpu && !again && session.givesLastScores) maxOf(GPU_STRIDE, TextModels.promptChunk) else TextModels.promptChunk

    private fun read(tokens: LongArray, position: Int, scored: Boolean): FloatArray? {
        if (session.isCancelled) throw CancellationException("the answer of $name was stopped: its session #${session.id} is closed")
        val all = history + tokens
        if (!again) try {
            return (if (staysOnGpu) runOnGpu(tokens, position, scored) else run(tokens, position, previous, scored)).also { history = all }
        } catch (e: ai.onnxruntime.OrtException) {
            if ((previous == null && kept == null) || "re-use buffer" !in e.message.orEmpty()) throw e
            again = true
            forget()
            logInternal("text model $name: its cache can't be fed back (${e.message?.substringAfter("Shape mismatch")?.take(60)}…); each step reads the whole text again")
        }
        history = all
        // The step that is asked for scores reads it all
        return if (scored) run(all, 0, null, true) else null
    }

    /** What a run of [read] at [start] is fed beside the cache, which is [cached] or empty */
    private fun texts(read: LongArray, start: Int, cached: Boolean, into: MutableMap<String, OnnxTensor>) {
        val total = start + read.size
        val n = read.size.toLong()
        into["input_ids"] = OrtFeeds.tensor(read, longArrayOf(1, n), type("input_ids"), "input_ids")
        if ("attention_mask" in session.inputNames) into["attention_mask"] = OrtFeeds.tensor(LongArray(total) { 1 }, longArrayOf(1, total.toLong()), type("attention_mask"), "attention_mask")
        if ("position_ids" in session.inputNames) into["position_ids"] = OrtFeeds.tensor(LongArray(read.size) { start + it.toLong() }, longArrayOf(1, n), type("position_ids"), "position_ids")
        if ("cache_position" in session.inputNames) into["cache_position"] = OrtFeeds.tensor(LongArray(read.size) { start + it.toLong() }, longArrayOf(n), type("cache_position"), "cache_position")
        if ("use_cache_branch" in session.inputNames) into["use_cache_branch"] = OrtFeeds.tensor(booleanArrayOf(cached), longArrayOf(1), type("use_cache_branch"), "use_cache_branch")
    }

    /** One run of [read] at [start], its keys and values staying on the GPU for the next */
    private fun runOnGpu(read: LongArray, start: Int, scored: Boolean): FloatArray? {
        val before = kept
        val feeds = LinkedHashMap<String, OnnxTensor>()
        val given = try {
            texts(read, start, before != null, feeds)
            if (before == null) layers.forEach { feeds[it] = emptyLayer(it) }
            if (session.givesLastScores) feeds[OnnxLastScores.FROM] = OrtFeeds.tensor(longArrayOf(-1), longArrayOf(1), ai.onnxruntime.OnnxJavaType.INT64)
            session.runKept(feeds, before, carried, carried.values, scores.takeIf { scored })
        } finally {
            feeds.values.forEach { it.close() }
        }
        kept = given.kept
        before?.close()
        return given.last
    }

    /** One run of [read] at [start], the keys and values of [past] as its past (none: an empty cache) */
    private fun run(read: LongArray, start: Int, past: OrtSession.Result?, scored: Boolean): FloatArray? {
        val tensors = LinkedHashMap<String, OnnxTensor>()
        val fresh = HashSet<String>()
        fun free() = tensors.forEach { (key, tensor) -> if (key !in layers || key in fresh) tensor.close() }
        val result = try {
            texts(read, start, past != null, tensors)
            layers.forEach { layer ->
                val from = past?.get(presentOf(layer))?.orElse(null) as? OnnxTensor
                tensors[layer] = from ?: emptyLayer(layer).also { fresh += layer }
            }
            session.run(tensors)
        } finally {
            free()
        }
        try {
            val row = if (scored) lastRow(result, read.size) else null
            past?.close()
            if (again) result.close() else previous = result
            return row
        } catch (e: Throwable) {
            result.close()
            throw e
        }
    }

    private fun lastRow(result: OrtSession.Result, rows: Int): FloatArray {
        // A float16 output is upcast by ONNX Runtime's getFloatBuffer
        val logits = ((result.get("logits").orElse(null) ?: result.get(0)) as OnnxTensor).floatBuffer
        val size = logits.remaining() / rows
        return FloatArray(size).also { logits.position(logits.remaining() - size + logits.position()); logits.get(it) }
    }

    /** `past_key_values.0.key` comes back as `present.0.key`; `past.0.key` as `present.0.key` */
    private fun presentOf(layer: String): String = when {
        layer.startsWith("past_key_values") -> layer.replaceFirst("past_key_values", "present")
        else -> layer.replaceFirst("past", "present")
    }

    private fun forget() {
        previous?.close()
        previous = null
        kept?.close()
        kept = null
    }

    override fun reset() {
        forget()
        history = LongArray(0)
    }

    /**
     * A layer's keys or values before anything is kept, in the type the graph declares: the batch 1, no past tokens
     * (every other size it leaves open 0), the rest of its shape as the graph has it
     */
    private fun emptyLayer(name: String): OnnxTensor {
        val info = session.inputs.getValue(name).info as ai.onnxruntime.TensorInfo
        val shape = info.shape
        val dims = LongArray(shape.size) { i -> if (shape[i] >= 0) shape[i] else if (i == 0) 1 else 0 }
        if (dims.none { it == 0L }) throw IllegalArgumentException("${this.name}: its cache input $name has no open size for the past (${shape.joinToString(", ", "[", "]")})")
        return OrtFeeds.empty(dims, info.type)
    }

    override fun close() {
        reset()
        if (owns) session.cancel()
    }

    private companion object {
        /** More gave nothing: 2,109 tokens took 0.32 s by 512, 0.43 by 1,024 and 0.39 in one run */
        const val GPU_STRIDE = 512
    }
}

/**
 * A decoder of any engine that takes named tensors ([InteractionModel.run] with a map): a TensorFlow, CoreML or AOTI
 * export of a decoder-only model. The same loop as [OrtDecoder], its keys and values carried as tensors from one run to
 * the next (each step copies them: simple, not fast). The model is not closed with it: it is the model's own
 */
internal class TensorDecoder(private val name: String, private val model: InteractionModel) : Decoder, HoldsMemory {
    override val holders: List<Any> get() = listOf(model)
    private val specs = model.inputs.associateBy { it.name }
    private val layers = specs.keys.filter { it.startsWith("past_key_values") || it.startsWith("past.") }
    private val known = setOf("input_ids", "attention_mask", "position_ids", "cache_position")
    private var kept: Map<String, OnnxTensor> = emptyMap()
    private var history = LongArray(0)
    private val count = java.util.concurrent.atomic.AtomicInteger()

    init {
        val unknown = specs.keys.filter { it !in known && it !in layers }
        require("input_ids" in specs && unknown.isEmpty()) {
            "$name can't be run as a text generator: " + (if ("input_ids" !in specs) "it takes no input_ids" else "it takes ${unknown.joinToString()}, which a text can't fill") +
                "; run(mapOf(…)) gives it tensors"
        }
    }

    /** The length its input is fixed at, when it keeps nothing between runs: a shorter text is filled up (what a GGUF is converted to for CoreML and AOTInductor) */
    private val fixed: Int? = specs["input_ids"]?.shape?.takeIf { layers.isEmpty() && it.size == 2 && it[1] > 1 }?.get(1)?.toInt()

    override val runtime = if (fixed != null && model is NativeModel) model.runtime else "tensors"
    override val capacity: Int? get() = fixed
    override val runs: Int get() = count.get()

    /** [history] filled up to [length] with zeros, a mask and a position of 0 among them */
    private fun filled(length: Int): FloatArray {
        val n = history.size
        require(n <= length) { "$name reads $length tokens at most, not $n" }
        val feeds = specs.keys.associateWith { input ->
            val values = LongArray(length) { i -> when {
                input == "cache_position" -> i.toLong()
                i >= n -> 0
                input == "input_ids" -> history[i]
                input == "attention_mask" -> 1
                else -> i.toLong()
            } }
            if (input == "cache_position") tensorOf(values, length.toLong()) else tensorOf(values, 1, length.toLong())
        }
        val out = try { model.run(feeds) } finally { OnnxValue.close(feeds) }
        count.incrementAndGet()
        return out.reading { gave ->
            val logits = gave["logits"] ?: gave.values.first()
            val size = logits.shape.last().toInt()
            val rows = logits.floats()
            // One row is the last token's; one for each has the text's last before what it was filled up with
            if (rows.size == size) rows else rows.copyOfRange((n - 1) * size, n * size)
        }
    }

    override fun step(tokens: LongArray, position: Int): FloatArray {
        val read = if (layers.isEmpty()) (history + tokens).also { history = it } else tokens
        if (fixed != null) return filled(fixed)
        val start = if (layers.isEmpty()) 0 else position
        val n = read.size.toLong()
        val feeds = LinkedHashMap<String, Any>()
        feeds["input_ids"] = tensorOf(read, 1, n)
        if ("attention_mask" in specs) feeds["attention_mask"] = tensorOf(LongArray(start + read.size) { 1 }, 1, (start + read.size).toLong())
        if ("position_ids" in specs) feeds["position_ids"] = tensorOf(LongArray(read.size) { start + it.toLong() }, 1, n)
        if ("cache_position" in specs) feeds["cache_position"] = tensorOf(LongArray(read.size) { start + it.toLong() }, n)
        layers.forEach { layer ->
            feeds[layer] = kept[layer.replaceFirst(Regex("^past(_key_values)?"), "present")] ?: run {
                val shape = specs.getValue(layer).shape ?: throw IllegalArgumentException("$name: its cache input $layer has no shape")
                val dims = LongArray(shape.size) { i -> if (shape[i] > 0) shape[i] else if (i == 0) 1 else 0 }
                require(dims.any { it == 0L }) { "$name: its cache input $layer is of a fixed size (${shape.joinToString(", ", "[", "]")}), which a step by step answer can't fill" }
                tensorOf(FloatArray(0), *dims)
            }
        }
        val out = try {
            model.run(feeds)
        } finally {
            // What the step before gave is read now, and so are the inputs made here
            feeds.values.forEach { (it as OnnxTensor).close() }
        }
        count.incrementAndGet()
        val logits = (out["logits"] ?: out.values.first()).floats()
        kept = if (layers.isEmpty()) emptyMap() else out.filterKeys { it.startsWith("present") }
        out.forEach { (output, t) -> if (output !in kept) t.close() }
        val size = logits.size / read.size
        return logits.copyOfRange(logits.size - size, logits.size)
    }

    override fun reset() {
        OnnxValue.close(kept)
        kept = emptyMap()
        history = LongArray(0)
    }

    override fun close() = reset()
}

/**
 * What a text model is, whatever runs it: its family (Qwen3 thinks aloud unless told not to), the tokens that end an
 * answer, its tokenizer and the chat template its turns are written in. A GenAI export says it in genai_config.json
 * ([genai]); a decoder-only ONNX export of the Hub in its config.json, generation_config.json and tokenizer_config.json
 * ([hub])
 */
internal class TextSetup(
    val family: String,
    val stops: Set<Long>,
    val tokenizer: File,
    val template: String,
    /** Whether a model with no template at all chats as its family would (a GenAI build); else it continues text */
    val guessChat: Boolean,
    /** What its chat template writes around the messages, when its converter kept that; for a format not known here */
    val turns: ChatTurns? = null,
) {
    companion object {
        fun genai(dir: File): TextSetup {
            val model = Json.parseToJsonElement(File(dir, "genai_config.json").readText()).jsonObject.getValue("model").jsonObject
            return TextSetup(
                family = model["type"]?.jsonPrimitive?.contentOrNull.orEmpty(),
                stops = ids(model["eos_token_id"]),
                tokenizer = File(dir, "tokenizer.json"),
                template = templateOf(listOf(dir)),
                guessChat = true,
            )
        }

        /** A Hub export whose files are in [homes], nearest first; null when it has no tokenizer.json */
        fun hub(homes: List<File>): TextSetup? {
            fun json(name: String) = homes.map { File(it, name) }.firstOrNull { it.isFile }
                ?.let { runCatching { Json.parseToJsonElement(it.readText()).jsonObject }.getOrNull() }
            val tokenizer = homes.map { File(it, "tokenizer.json") }.firstOrNull { it.isFile } ?: return null
            val config = json("config.json")
            val generation = json("generation_config.json")
            return TextSetup(
                family = config?.get("model_type")?.jsonPrimitive?.contentOrNull.orEmpty(),
                stops = ids(generation?.get("eos_token_id")) + ids(config?.get("eos_token_id")),
                tokenizer = tokenizer,
                template = templateOf(homes),
                guessChat = false,
                turns = ChatTurns.of(json("tokenizer_config.json")?.get("chat_turns") as? kotlinx.serialization.json.JsonObject),
            )
        }

        private fun ids(id: kotlinx.serialization.json.JsonElement?): Set<Long> =
            ((id as? JsonArray)?.mapNotNull { it.jsonPrimitive.intOrNull?.toLong() } ?: listOfNotNull((id as? kotlinx.serialization.json.JsonPrimitive)?.intOrNull?.toLong())).toSet()

        /** The chat template's text: chat_template.jinja, else the chat_template of tokenizer_config.json; empty when neither has one */
        private fun templateOf(homes: List<File>): String {
            homes.map { File(it, "chat_template.jinja") }.firstOrNull { it.isFile }?.let { return it.readText() }
            val config = homes.map { File(it, "tokenizer_config.json") }.firstOrNull { it.isFile } ?: return ""
            val chat = runCatching { Json.parseToJsonElement(config.readText()).jsonObject["chat_template"] }.getOrNull() ?: return ""
            return (chat as? kotlinx.serialization.json.JsonPrimitive)?.contentOrNull ?: chat.toString()
        }
    }
}

/**
 * A chat format as the text around its messages, which the converter finds by running the model's own template on
 * stand-ins (amieconv.ggufs._turns): [begin], a question, [answer], what the model said, [ask], the next question, [last]
 */
internal class ChatTurns(
    private val begin: String,
    private val answer: String,
    private val ask: String,
    private val last: String,
    /** Before and after what the system says; null when the format has no place for it */
    private val system: Pair<String, String>?,
    /** The token that ends the model's turn */
    val end: String?,
) {
    /** [messages], each a role and what it says, as the model reads them, its own turn begun */
    fun write(messages: List<Pair<String, String>>): String = buildString {
        val told = messages.filter { it.first == "system" }.joinToString("\n\n") { it.second }
        // Two of the same side after each other are one: the format takes them in turns
        val turns = ArrayList<Pair<Boolean, String>>()
        for ((role, content) in messages) if (role != "system") {
            val own = role == "assistant"
            if (turns.lastOrNull()?.first == own) turns += own to turns.removeAt(turns.lastIndex).second + "\n\n" + content else turns += own to content
        }
        if (turns.firstOrNull()?.first != false) turns.add(0, false to "")
        if (told.isNotEmpty() && system == null) turns[0] = false to listOf(told, turns[0].second).filter { it.isNotEmpty() }.joinToString("\n\n")
        append(if (told.isNotEmpty() && system != null) system.first + told + system.second else begin)
        turns.forEachIndexed { i, (own, content) ->
            if (i > 0) append(if (own) answer else ask)
            append(content)
        }
        // After an answer of its own it goes on with it
        if (!turns.last().first) append(last)
    }

    companion object {
        fun of(said: kotlinx.serialization.json.JsonObject?): ChatTurns? {
            fun text(name: String) = said?.get(name)?.jsonPrimitive?.contentOrNull
            val system = (said?.get("system") as? JsonArray)?.map { it.jsonPrimitive.content }?.takeIf { it.size == 2 }
            return ChatTurns(text("begin") ?: return null, text("answer") ?: return null, text("ask") ?: return null, text("last") ?: return null,
                system?.let { it[0] to it[1] }, text("end"))
        }
    }
}

/**
 * One text model: [inference] answers a text, or a chat completions request given as JSON. A model answers one
 * request at a time. A stopped script or a closed session ends the answer at the next token. What runs it is its
 * [Decoder]: ONNX Runtime unless one is handed in
 */
class TextModel internal constructor(
    val name: String,
    private val setup: TextSetup,
    decoder: Decoder,
) : InteractionModel, HoldsMemory {
    /** A GenAI export of AMP/models/text, on ONNX Runtime unless [decoder] makes it another Decoder (initModelOptimized's) */
    internal constructor(name: String, dir: File, decoder: ((kotlinx.serialization.json.JsonObject) -> Decoder)? = null) :
        this(name, TextSetup.genai(dir), genaiDecoder(name, dir, decoder))

    private val family = setup.family
    private val steps: Decoder = decoder
    override val holders: List<Any> get() = listOf(steps)
    private val tokenizer = try {
        ModelText.openTokenizer(setup.tokenizer, mapOf("addSpecialTokens" to "false", "truncation" to "false", "padding" to "false"))
    } catch (e: Throwable) {
        runCatching { steps.close() }
        throw e
    }

    /** The tokens that end an answer: the model's own, and the end of a turn in its chat format */
    private val stops: Set<Long> = setup.stops + turnEnds()

    private val answered = java.util.concurrent.atomic.AtomicLong()

    /** "onnxruntime" or "executorch" */
    val runtime: String get() = steps.runtime

    override val abilities = setOf("run", "chat", "generate")

    override fun inference(text: String): List<String> {
        val request = text.takeIf { it.trimStart().startsWith("{") }?.let { runCatching { Json.parseToJsonElement(it).jsonObject }.getOrNull() }
        val turns = request?.get("messages")?.jsonArray?.map { Asked.turn(it.jsonObject) }
            ?: listOf(eyes?.let { Asked.aboutPicture(text, if (documents) "Convert this page to docling." else "Read all the text in this image.") } ?: Turn("user", text))
        val pictures = turns.flatMap { it.pictures }
        require(pictures.isEmpty() || eyes != null) { "text model $name reads no pictures" }
        // What is read off a picture is the likeliest, not drawn: a digit has no second best
        val temperature = request?.get("temperature")?.jsonPrimitive?.doubleOrNull ?: if (pictures.isEmpty() && rewriter == null) 0.7 else 0.0
        val most = request?.get("max_tokens")?.jsonPrimitive?.intOrNull?.takeIf { it > 0 } ?: if (pictures.isNotEmpty() && documents) Int.MAX_VALUE else DEFAULT_TOKENS
        if (pictures.isEmpty()) return listOf(generate(prompt(turns.map { it.role to it.text }), temperature, most).text)
        val first = look(turns, pictures, temperature, most)
        // A photo in bad light can leave a model repeating itself; the same page gray and evened is often read
        val answer = if (!first.stuck) first.text else look(turns, pictures.map { it.evened() }, temperature, most).let { second ->
            logInternal("text model $name: it repeated itself on the picture" + if (second.stuck) ", and again with its light evened: what it read before that is the answer" else "; read again with its light evened")
            (if (second.stuck) first else second).text
        }
        // Its tags are asked for by {"response_format": {"type": "doctags"}}; else what the page says
        val tags = (request?.get("response_format") as? kotlinx.serialization.json.JsonObject)?.get("type")?.jsonPrimitive?.contentOrNull == "doctags"
        return listOf(if (documents && !tags) DocTags.plain(answer) else answer)
    }

    /** The answer to [turns], whose pictures are [pictures] */
    private fun look(turns: List<Turn>, pictures: List<org.example.project.components.terminal.window.controller.modelLoaders.imported.Photo>, temperature: Double, most: Int): Answer {
        val cut = pictures.map { eyes!!.rules.tiles(it) }
        val given = cut.iterator()
        val messages = turns.map { turn ->
            val parts = turn.text.split(PictureRules.IMAGE)
            require(parts.size == turn.pictures.size + 1) { "text model $name: a message's text says ${PictureRules.IMAGE}, which stands for a picture; it has ${turn.pictures.size}" }
            turn.role to parts.first() + parts.drop(1).joinToString("") { eyes!!.rules.text(given.next()) + it }
        }
        return generate(prompt(messages), temperature, most, cut.flatMap { it.pixels })
    }

    /** [stuck]: it was stopped because it repeated itself ([Repeats]) */
    private class Answer(val text: String, val stuck: Boolean = false)

    /** What writes another text of the one it is given, when its program does: not a chat, and not a text it goes on with */
    private val rewriter = steps as? Rewriter

    /** What reads pictures, when its program does */
    private val eyes = steps as? PictureReader

    /** Whether it turns a page into DocTags */
    private val documents: Boolean = eyes != null && runCatching { tokenizer.encode(DocTags.MARK).ids.size == 1 }.getOrDefault(false)

    /**
     * How its chat template marks turns, read from the template itself (tokenizer_config.json or chat_template.jinja),
     * since a family doesn't say it: TinyLlama is a llama that chats as Zephyr does
     */
    private val chat: String = run {
        val template = setup.template
        when {
            "<|start_header_id|>" in template -> "llama3"
            "<end_of_utterance>" in template -> "idefics"
            "<|im_start|>" in template -> "chatml"
            "<start_of_turn>" in template -> "gemma"
            "<|user|>" in template && "<|end|>" in template -> "phi3"
            "<|user|>" in template -> "zephyr"
            "<|start_of_role|>" in template -> "granite"
            template.isBlank() && setup.guessChat && family.startsWith("llama") -> "llama3"
            template.isBlank() && setup.guessChat -> "chatml"
            setup.turns != null -> "own"
            else -> "plain"
        }
    }

    /** The token that ends a turn in its chat format, when the tokenizer has it as one token */
    private fun turnEnds(): Set<Long> {
        val marks = listOf("<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>", "<|end_of_text|>", "<end_of_utterance>") + listOfNotNull(setup.turns?.end)
        return marks.mapNotNull { mark -> runCatching { tokenizer.encode(mark).ids.singleOrNull() }.getOrNull() }.toSet()
    }

    /** The chat format of the model's template; each family marks the turns of a chat its own way */
    private fun prompt(messages: List<Pair<String, String>>): String = when (chat) {
        "gemma" -> "<bos>" + withoutSystem(messages).joinToString("") { (role, content) -> "<start_of_turn>${if (role == "assistant") "model" else role}\n$content<end_of_turn>\n" } + "<start_of_turn>model\n"
        "phi3" -> messages.joinToString("") { (role, content) -> "<|$role|>\n$content<|end|>\n" } + "<|assistant|>\n"
        "zephyr" -> messages.joinToString("") { (role, content) -> "<|$role|>\n$content</s>\n" } + "<|assistant|>\n"
        "granite" -> messages.joinToString("") { (role, content) -> "<|start_of_role|>$role<|end_of_role|>$content<|end_of_text|>\n" } + "<|start_of_role|>assistant<|end_of_role|>"
        // SmolVLM's: a space before what is said, none before a picture
        "idefics" -> "<|im_start|>" + messages.joinToString("") { (role, content) ->
            "${role.replaceFirstChar { it.uppercase() }}:${if (content.startsWith("<fake_token_around_image>")) "" else " "}$content<end_of_utterance>\n" } + "Assistant:"
        "own" -> setup.turns!!.write(messages)
        // A base model with no chat template continues the text
        "plain" -> messages.joinToString("\n") { it.second }
        "llama3" -> "<|begin_of_text|>" +
            messages.joinToString("") { (role, content) -> "<|start_header_id|>$role<|end_header_id|>\n\n$content<|eot_id|>" } +
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        // ChatML; Qwen3 thinks aloud first unless its think block comes already empty
        else -> messages.joinToString("") { (role, content) -> "<|im_start|>$role\n$content<|im_end|>\n" } + "<|im_start|>assistant\n" +
            if (family == "qwen3") "<think>\n\n</think>\n\n" else ""
    }

    /** Gemma has no system turn: what it says goes before the first thing the user says, as Gemma's own template has it */
    private fun withoutSystem(messages: List<Pair<String, String>>): List<Pair<String, String>> {
        val system = messages.filter { it.first == "system" }.joinToString("\n\n") { it.second }
        val rest = messages.filter { it.first != "system" }
        if (system.isEmpty()) return rest
        if (rest.isEmpty()) return listOf("user" to system)
        return listOf(rest.first().first to system + "\n\n" + rest.first().second) + rest.drop(1)
    }

    @Synchronized
    private fun generate(prompt: String, temperature: Double, most: Int, tiles: List<FloatArray> = emptyList()): Answer {
        // A text a base model continues gets the tokenizer's own specials (Llama's BOS); a chat format writes its own
        val given = if (chat == "plain") tokenizer.encode(prompt, true, false).ids else tokenizer.encode(prompt).ids
        require(given.isNotEmpty()) { "text model $name: the prompt has no tokens" }
        val capacity = steps.capacity
        if (rewriter != null && given.size > rewriter.longest) throw IllegalArgumentException(
            "text model $name: the text is ${given.size} tokens, and its ${steps.runtime} program reads ${rewriter.longest} at most")
        if (rewriter == null && capacity != null && given.size >= capacity) throw IllegalArgumentException(
            "text model $name: the prompt is ${given.size} tokens, and its ${steps.runtime} program keeps $capacity at most, its answer included")
        val made = ArrayList<Long>()
        var stuck = false
        val tables = if (tiles.isNotEmpty() && documents) DocTags.Tables { tag -> tokenizer.encode(tag).ids.singleOrNull() } else null
        var input = if (rewriter == null) given else longArrayOf(rewriter.start)
        var seen = 0
        steps.reset()
        try {
            rewriter?.read(given)
            if (tiles.isNotEmpty()) eyes!!.show(tiles.map {
                if (Thread.currentThread().isInterrupted) throw CancellationException("the answer of $name was stopped")
                eyes.look(it)
            })
            while (made.size < most) {
                if (Thread.currentThread().isInterrupted) throw CancellationException("the answer of $name was stopped")
                // The prompt is read in parts into the kept keys and values, its last token alone: only that run's
                // logits are read, one row
                if (input.size > 1) {
                    val part = input.copyOfRange(0, minOf(steps.stride, input.size - 1))
                    steps.skim(part, seen)
                    seen += part.size
                    input = input.copyOfRange(part.size, input.size)
                    continue
                }
                val logits = steps.step(input, seen)
                seen += 1
                tables?.not?.let { logits[it] = Float.NEGATIVE_INFINITY }
                // A page says the same word as often as it does, and a corrected text as often as the one it is of
                val next = if (tiles.isEmpty() && rewriter == null) choose(logits, temperature, made) else choose(logits, temperature, emptyList())
                if (next in stops) break
                made += next
                tables?.wrote(next)
                if (tiles.isNotEmpty() && made.size % 16 == 0) Repeats.keep(made)?.let { keep -> made.subList(keep, made.size).clear(); stuck = true }
                if (stuck) break
                if (capacity != null && seen >= capacity) break
                input = longArrayOf(next)
            }
        } finally {
            steps.reset()
        }
        answered.addAndGet(made.size.toLong())
        return Answer(tokenizer.decode(made.toLongArray(), tiles.isEmpty() || !documents).removeSuffix("<|end_of_text|>").trim(), stuck)
    }

    /** The next token: none but the best at temperature 0, else drawn from the best few, what was just said counting less */
    private fun choose(logits: FloatArray, temperature: Double, made: List<Long>): Long {
        made.takeLast(REPEAT_WINDOW).toSet().forEach { id ->
            val i = id.toInt()
            logits[i] = if (logits[i] > 0) logits[i] / REPEAT_PENALTY else logits[i] * REPEAT_PENALTY
        }
        val best = best(logits, if (temperature <= 0.0) 1 else TOP_K)
        if (temperature <= 0.0) return best.first().toLong()
        val weights = best.map { exp((logits[it] - logits[best.first()]) / temperature) }
        var draw = Random.nextDouble(weights.sum())
        best.forEachIndexed { index, id ->
            draw -= weights[index]
            if (draw <= 0) return id.toLong()
        }
        return best.first().toLong()
    }

    override fun getStatus(): Any = mapOf(
        "model" to name,
        "family" to family,
        "runtime" to steps.runtime,
        "tokens answered" to answered.get(),
        "runs" to steps.runs,
        // The question and the answer together; null when nothing fixes it
        "tokens kept" to steps.capacity,
    ) + steps.details

    override fun close() {
        steps.close()
        tokenizer.close()
        logInternal("text model $name: closed")
    }

    internal companion object {
        /** The decoder of a GenAI export in [dir]: [make]'s when given, else ONNX Runtime's */
        private fun genaiDecoder(name: String, dir: File, make: ((kotlinx.serialization.json.JsonObject) -> Decoder)?): Decoder {
            val model = Json.parseToJsonElement(File(dir, "genai_config.json").readText()).jsonObject.getValue("model").jsonObject
            return make?.invoke(model) ?: OrtDecoder(name, dir, model.getValue("decoder").jsonObject)
        }

        /**
         * A decoder-only ONNX export of the Hub as a text model: [session], the model's own (not closed with it), run
         * step by step with its KV cache, its tokenizer, template and end tokens from [homes]. Null when it has no
         * tokenizer.json there
         */
        fun hub(name: String, session: ManagedSession, homes: List<File>): TextModel? {
            val setup = TextSetup.hub(homes) ?: return null
            return TextModel(name, setup, OrtDecoder(name, session, owns = false))
        }

        /** The same over a model of another engine that takes named tensors ([TensorDecoder]); the model is not closed with it */
        fun hub(name: String, model: InteractionModel, homes: List<File>): TextModel? {
            val setup = TextSetup.hub(homes) ?: return null
            return TextModel(name, setup, TensorDecoder(name, model))
        }

        /**
         * Whether a model with [inputs] writes text: input_ids with a KV cache or position_ids. One that takes a mask
         * alone may as well be an encoder: it is told by its config.json in [homes] (GemmaForCausalLM) and by giving
         * a number for each word of the vocabulary, which the same model made for vectors doesn't
         */
        fun isDecoder(inputs: Collection<String>, outputs: List<vektor.TensorSpec> = emptyList(), homes: List<File> = emptyList()): Boolean {
            if ("input_ids" !in inputs || "decoder_input_ids" in inputs) return false
            if (inputs.any { it.startsWith("past_key_values") || it == "position_ids" }) return true
            if (inputs.any { it != "input_ids" && it != "attention_mask" }) return false
            val words = outputs.firstOrNull()?.shape?.takeIf { it.size == 3 }?.last() ?: return false
            val config = homes.map { File(it, "config.json") }.firstOrNull { it.isFile }
                ?.let { runCatching { Json.parseToJsonElement(it.readText()).jsonObject }.getOrNull() } ?: return false
            val made = (config["architectures"] as? JsonArray)?.mapNotNull { it.jsonPrimitive.contentOrNull }.orEmpty()
            return made.any { it.endsWith("ForCausalLM") || it.endsWith("LMHeadModel") } && config["vocab_size"]?.jsonPrimitive?.intOrNull?.toLong() == words
        }

        /**
         * The places of the [count] highest of [scores], the highest first and of equals the first. Read once over
         * with the best so far beside it: sorting a vocabulary for every word took longer than the model did
         */
        fun best(scores: FloatArray, count: Int): List<Int> {
            val places = IntArray(minOf(count, scores.size))
            var held = 0
            for (i in scores.indices) {
                val score = scores[i]
                if (held == places.size && score <= scores[places[held - 1]]) continue
                var at = if (held < places.size) held++ else held - 1
                while (at > 0 && scores[places[at - 1]] < score) { places[at] = places[at - 1]; at-- }
                places[at] = i
            }
            return places.toList()
        }

        const val DEFAULT_TOKENS = 256
        const val TOP_K = 40
        const val REPEAT_WINDOW = 64
        const val REPEAT_PENALTY = 1.05f
    }
}
