package org.example.project.components.terminal.window.controller.runtime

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
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import java.io.File
import java.util.concurrent.CancellationException
import kotlin.math.exp
import kotlin.random.Random
import org.example.project.amp.ModelFolders

/**
 * The text generation models of AMP/models/text/<name>: ONNX Runtime GenAI exports (a genai_config.json, a decoder
 * and a tokenizer.json), run on the app's own ONNX Runtime. initMod("name") opens one as any other model, so it is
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
 * cache inside, from initModOptim)
 */
interface Decoder : AutoCloseable {
    /** "onnxruntime", "executorch" */
    val runtime: String

    /** How many tokens it keeps at most, prompt and answer; null when nothing fixes it */
    val capacity: Int?

    /** How many steps it ran */
    val runs: Int

    /** Reads [tokens], the first at [position], and returns the next token's logits after the last of them */
    fun step(tokens: LongArray, position: Int): FloatArray

    /** Forgets what it read: the next step starts a new text at position 0 */
    fun reset()
}

/**
 * A decoder on ONNX Runtime: a GenAI export, or any decoder-only ONNX export of the Hub (onnx-community's, Xenova's,
 * optimum's). Its keys and values (`present.*`) come back from each run and are handed to the next as
 * `past_key_values.*`, in the type the graph declares (float16 for a q4f16 export, Phi-3's GenAI builds). What it fills
 * is what the graph takes: `input_ids`, and when it has them `attention_mask`, `position_ids`, `cache_position` and a
 * merged decoder's `use_cache_branch`. A graph with no cache inputs is given the whole text again at every step.
 * [owns] says whether closing it closes [session]: an imported model shares its own session with it
 */
internal class OrtDecoder(private val name: String, private val session: ManagedSession, private val owns: Boolean = true) : Decoder {
    constructor(name: String, dir: File, decoderConfig: kotlinx.serialization.json.JsonObject) :
        this(name, OrtSessions.open("module:$name", File(dir, decoderConfig.getValue("filename").jsonPrimitive.content).path))

    // What the graph says of itself: the size of a layer's kept keys and values, and which inputs it wants
    private val layers = session.inputNames.filter { it.startsWith("past_key_values") || it.startsWith("past.") }
    private val known = setOf("input_ids", "attention_mask", "position_ids", "cache_position", "use_cache_branch")
    private var previous: OrtSession.Result? = null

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

    override fun step(tokens: LongArray, position: Int): FloatArray {
        val all = history + tokens
        if (!again) try {
            return run(tokens, position, previous).also { history = all }
        } catch (e: ai.onnxruntime.OrtException) {
            if (previous == null || "re-use buffer" !in e.message.orEmpty()) throw e
            again = true
            previous?.close()
            previous = null
            logInternal("text model $name: its cache can't be fed back (${e.message?.substringAfter("Shape mismatch")?.take(60)}…); each step reads the whole text again")
        }
        history = all
        return run(all, 0, null)
    }

    /** One run of [read] at [start], the keys and values of [kept] as its past (none: an empty cache) */
    private fun run(read: LongArray, start: Int, kept: OrtSession.Result?): FloatArray {
        val total = start + read.size
        val n = read.size.toLong()
        val tensors = LinkedHashMap<String, OnnxTensor>()
        val fresh = HashSet<String>()
        try {
            tensors["input_ids"] = OrtFeeds.tensor(read, longArrayOf(1, n), type("input_ids"), "input_ids")
            if ("attention_mask" in session.inputNames) tensors["attention_mask"] = OrtFeeds.tensor(LongArray(total) { 1 }, longArrayOf(1, total.toLong()), type("attention_mask"), "attention_mask")
            if ("position_ids" in session.inputNames) tensors["position_ids"] = OrtFeeds.tensor(LongArray(read.size) { start + it.toLong() }, longArrayOf(1, n), type("position_ids"), "position_ids")
            if ("cache_position" in session.inputNames) tensors["cache_position"] = OrtFeeds.tensor(LongArray(read.size) { start + it.toLong() }, longArrayOf(n), type("cache_position"), "cache_position")
            if ("use_cache_branch" in session.inputNames) tensors["use_cache_branch"] = OrtFeeds.tensor(booleanArrayOf(kept != null), longArrayOf(1), type("use_cache_branch"), "use_cache_branch")
            layers.forEach { layer ->
                val carried = kept?.get(presentOf(layer))?.orElse(null) as? OnnxTensor
                tensors[layer] = carried ?: emptyLayer(layer).also { fresh += layer }
            }
        } catch (e: Throwable) {
            tensors.forEach { (key, tensor) -> if (key !in layers || key in fresh) tensor.close() }
            throw e
        }
        val result = try {
            session.run(tensors)
        } finally {
            tensors.forEach { (key, tensor) -> if (key !in layers || key in fresh) tensor.close() }
        }
        try {
            val logitsTensor = (result.get("logits").orElse(null) ?: result.get(0)) as OnnxTensor
            // A float16 output is upcast by ONNX Runtime's getFloatBuffer
            val logits = logitsTensor.floatBuffer
            val size = logits.remaining() / read.size
            val row = FloatArray(size).also { logits.position(logits.remaining() - size + logits.position()); logits.get(it) }
            kept?.close()
            if (again) result.close() else previous = result
            return row
        } catch (e: Throwable) {
            result.close()
            throw e
        }
    }

    /** `past_key_values.0.key` comes back as `present.0.key`; `past.0.key` as `present.0.key` */
    private fun presentOf(layer: String): String = when {
        layer.startsWith("past_key_values") -> layer.replaceFirst("past_key_values", "present")
        else -> layer.replaceFirst("past", "present")
    }

    override fun reset() {
        previous?.close()
        previous = null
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
}

/**
 * A decoder of any engine that takes named tensors ([InteractionModel.run] with a map): a TensorFlow, CoreML or AOTI
 * export of a decoder-only model. The same loop as [OrtDecoder], its keys and values carried as arrays from one run to
 * the next (each step copies them: simple, not fast). The model is not closed with it: it is the model's own
 */
internal class TensorDecoder(private val name: String, private val model: InteractionModel) : Decoder {
    private val specs = model.inputs.associateBy { it.name }
    private val layers = specs.keys.filter { it.startsWith("past_key_values") || it.startsWith("past.") }
    private val known = setOf("input_ids", "attention_mask", "position_ids", "cache_position")
    private var kept: Map<String, Tensor>? = null
    private var history = LongArray(0)
    private val count = java.util.concurrent.atomic.AtomicInteger()

    init {
        val unknown = specs.keys.filter { it !in known && it !in layers }
        require("input_ids" in specs && unknown.isEmpty()) {
            "$name can't be run as a text generator: " + (if ("input_ids" !in specs) "it takes no input_ids" else "it takes ${unknown.joinToString()}, which a text can't fill") +
                "; run(mapOf(…)) gives it tensors"
        }
    }

    override val runtime = "tensors"
    override val capacity: Int? = null
    override val runs: Int get() = count.get()

    override fun step(tokens: LongArray, position: Int): FloatArray {
        val read = if (layers.isEmpty()) (history + tokens).also { history = it } else tokens
        val start = if (layers.isEmpty()) 0 else position
        val n = read.size.toLong()
        val feeds = LinkedHashMap<String, Any>()
        feeds["input_ids"] = Tensor.of(read, 1, n)
        if ("attention_mask" in specs) feeds["attention_mask"] = Tensor.of(LongArray(start + read.size) { 1 }, 1, (start + read.size).toLong())
        if ("position_ids" in specs) feeds["position_ids"] = Tensor.of(LongArray(read.size) { start + it.toLong() }, 1, n)
        if ("cache_position" in specs) feeds["cache_position"] = Tensor.of(LongArray(read.size) { start + it.toLong() }, n)
        layers.forEach { layer ->
            feeds[layer] = kept?.get(layer.replaceFirst(Regex("^past(_key_values)?"), "present")) ?: run {
                val shape = specs.getValue(layer).shape ?: throw IllegalArgumentException("$name: its cache input $layer has no shape")
                val dims = LongArray(shape.size) { i -> if (shape[i] > 0) shape[i] else if (i == 0) 1 else 0 }
                require(dims.any { it == 0L }) { "$name: its cache input $layer is of a fixed size (${shape.joinToString(", ", "[", "]")}), which a step by step answer can't fill" }
                Tensor.of(FloatArray(0), *dims)
            }
        }
        val out = model.run(feeds)
        count.incrementAndGet()
        if (layers.isNotEmpty()) kept = out.filterKeys { it.startsWith("present") }
        val logits = (out["logits"] ?: out.values.first()).floats()
        val size = logits.size / read.size
        return logits.copyOfRange(logits.size - size, logits.size)
    }

    override fun reset() {
        kept = null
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
 * One text model: [inference] answers a text, or a chat completions request given as JSON. A model answers one
 * request at a time. A stopped script or a closed session ends the answer at the next token. What runs it is its
 * [Decoder]: ONNX Runtime unless one is handed in
 */
class TextModel internal constructor(
    val name: String,
    private val setup: TextSetup,
    decoder: Decoder,
) : InteractionModel {
    /** A GenAI export of AMP/models/text, on ONNX Runtime unless [decoder] makes it another Decoder (initModOptim's) */
    internal constructor(name: String, dir: File, decoder: ((kotlinx.serialization.json.JsonObject) -> Decoder)? = null) :
        this(name, TextSetup.genai(dir), genaiDecoder(name, dir, decoder))

    private val family = setup.family
    private val steps: Decoder = decoder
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
        val messages = request?.get("messages")?.jsonArray?.map { it.jsonObject.getValue("role").jsonPrimitive.content to it.jsonObject.getValue("content").jsonPrimitive.content }
            ?: listOf("user" to text)
        val temperature = request?.get("temperature")?.jsonPrimitive?.doubleOrNull ?: 0.7
        val most = request?.get("max_tokens")?.jsonPrimitive?.intOrNull?.takeIf { it > 0 } ?: DEFAULT_TOKENS
        return listOf(generate(prompt(messages), temperature, most))
    }

    /**
     * How its chat template marks turns, read from the template itself (tokenizer_config.json or chat_template.jinja),
     * since a family doesn't say it: TinyLlama is a llama that chats as Zephyr does
     */
    private val chat: String = run {
        val template = setup.template
        when {
            "<|start_header_id|>" in template -> "llama3"
            "<|im_start|>" in template -> "chatml"
            "<start_of_turn>" in template -> "gemma"
            "<|user|>" in template && "<|end|>" in template -> "phi3"
            "<|user|>" in template -> "zephyr"
            "<|start_of_role|>" in template -> "granite"
            template.isBlank() && setup.guessChat && family.startsWith("llama") -> "llama3"
            template.isBlank() && setup.guessChat -> "chatml"
            else -> "plain"
        }
    }

    /** The token that ends a turn in its chat format, when the tokenizer has it as one token */
    private fun turnEnds(): Set<Long> {
        val marks = listOf("<|im_end|>", "<end_of_turn>", "<|eot_id|>", "<|end|>", "<|end_of_text|>")
        return marks.mapNotNull { mark -> runCatching { tokenizer.encode(mark).ids.singleOrNull() }.getOrNull() }.toSet()
    }

    /** The chat format of the model's template; each family marks the turns of a chat its own way */
    private fun prompt(messages: List<Pair<String, String>>): String = when (chat) {
        "gemma" -> "<bos>" + withoutSystem(messages).joinToString("") { (role, content) -> "<start_of_turn>${if (role == "assistant") "model" else role}\n$content<end_of_turn>\n" } + "<start_of_turn>model\n"
        "phi3" -> messages.joinToString("") { (role, content) -> "<|$role|>\n$content<|end|>\n" } + "<|assistant|>\n"
        "zephyr" -> messages.joinToString("") { (role, content) -> "<|$role|>\n$content</s>\n" } + "<|assistant|>\n"
        "granite" -> messages.joinToString("") { (role, content) -> "<|start_of_role|>$role<|end_of_role|>$content<|end_of_text|>\n" } + "<|start_of_role|>assistant<|end_of_role|>"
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
    private fun generate(prompt: String, temperature: Double, most: Int): String {
        // A text a base model continues gets the tokenizer's own specials (Llama's BOS); a chat format writes its own
        val given = if (chat == "plain") tokenizer.encode(prompt, true, false).ids else tokenizer.encode(prompt).ids
        require(given.isNotEmpty()) { "text model $name: the prompt has no tokens" }
        val capacity = steps.capacity
        if (capacity != null && given.size >= capacity) throw IllegalArgumentException(
            "text model $name: the prompt is ${given.size} tokens, and its ${steps.runtime} program keeps $capacity at most, its answer included")
        val made = ArrayList<Long>()
        var input = given
        var seen = 0
        steps.reset()
        try {
            while (made.size < most) {
                if (Thread.currentThread().isInterrupted) throw CancellationException("the answer of $name was stopped")
                // The prompt is read in parts into the kept keys and values, its last token alone: only that run's
                // logits are read, one row
                val step = if (input.size == 1) input else input.copyOfRange(0, minOf(TextModels.promptChunk, input.size - 1))
                val logits = steps.step(step, seen)
                seen += step.size
                input = input.copyOfRange(step.size, input.size)
                if (input.isNotEmpty()) continue
                val next = choose(logits, temperature, made)
                if (next in stops) break
                made += next
                if (capacity != null && seen >= capacity) break
                input = longArrayOf(next)
            }
        } finally {
            steps.reset()
        }
        answered.addAndGet(made.size.toLong())
        return tokenizer.decode(made.toLongArray(), true).trim()
    }

    /** The next token: none but the best at temperature 0, else drawn from the best few, what was just said counting less */
    private fun choose(logits: FloatArray, temperature: Double, made: List<Long>): Long {
        made.takeLast(REPEAT_WINDOW).toSet().forEach { id ->
            val i = id.toInt()
            logits[i] = if (logits[i] > 0) logits[i] / REPEAT_PENALTY else logits[i] * REPEAT_PENALTY
        }
        val best = logits.indices.sortedByDescending { logits[it] }.take(TOP_K)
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
    )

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

        /** Whether a model's input names are a decoder's: input_ids with a KV cache or position_ids */
        fun isDecoder(inputs: Collection<String>): Boolean = "input_ids" in inputs &&
            inputs.any { it.startsWith("past_key_values") || it == "position_ids" } && "decoder_input_ids" !in inputs

        const val DEFAULT_TOKENS = 256
        const val TOP_K = 40
        const val REPEAT_WINDOW = 64
        const val REPEAT_PENALTY = 1.05f
    }
}
