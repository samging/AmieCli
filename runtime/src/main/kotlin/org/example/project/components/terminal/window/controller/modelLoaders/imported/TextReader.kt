package org.example.project.components.terminal.window.controller.modelLoaders.imported

import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import java.io.File
import kotlin.math.sqrt
import vektor.shape
import vektor.reading
import vektor.line
import vektor.isFloat
import vektor.floats

/** Why embed doesn't go with about */
internal const val ONE_VECTOR = "embed takes the vector of one text; about is for a model that answers from a text, or scores two together"

/** A text as a model of token ids takes it: a value a token in each, [tokens] their words */
internal class TextIn(val ids: LongArray, val mask: LongArray, val types: LongArray, val tokens: List<String>) {
    constructor(ids: LongArray, tokens: List<String> = ids.map { it.toString() }) : this(ids, LongArray(ids.size) { 1 }, LongArray(ids.size), tokens)

    /** What it gives the input called [name]; null for an input text can't fill */
    fun of(name: String): LongArray? = when (name.substringBefore(':').lowercase()) {
        "attention_mask", "mask" -> mask
        "token_type_ids", "segment_ids" -> types
        else -> ModelText.idsInput(name, ids)
    }
}

/**
 * Reads a text for a model of token ids and says what its outputs mean, whatever runs it: the runtime only gives the
 * tensors of a [TextIn]. Everything comes from the files beside the model ([homes]) and is read when first needed: a
 * model asked for numbers only never opens its tokenizer.
 */
internal class TextReader(
    private val name: String,
    private val homes: List<File>,
    /** What the model says it takes and gives, asked when a text comes; empty when it can't say */
    private val inputs: () -> List<TensorSpec> = { emptyList() },
    private val outputs: () -> List<TensorSpec> = { emptyList() },
) : AutoCloseable {
    private val tokenizerFile: File? = ModelText.find(homes, "tokenizer.json")
    private val tokenizerOnce = lazy { tokenizerFile?.let { ModelText.openTokenizer(it, if (cutsItself(it)) UNPADDED else UNPADDED + ("truncation" to "false")) } }
    private val tokenizer: HuggingFaceTokenizer? by tokenizerOnce

    /** The tokenizer that cuts nothing, for a text read in parts: the same one, unless its file has a length of its own */
    private val uncutOnce = lazy { tokenizerFile?.let { if (cutsItself(it)) ModelText.openTokenizer(it, UNPADDED + ("truncation" to "false")) else tokenizer } }

    /** Whether text becomes ids here; without it only the caller's own ids do */
    val hasTokenizer: Boolean get() = tokenizerFile != null

    private val config: JsonObject? by lazy { json("config.json") }
    private val tokenizerConfig: JsonObject? by lazy { json("tokenizer_config.json") }
    val labels: Map<Int, String> by lazy { ModelText.labels(homes) }
    private val head: LanguageHead? by lazy { config?.let { runCatching { ModelText.languageHead(it) }.getOrNull() } }

    /** Labels that can hold together, each scored by itself */
    private val alone: Boolean by lazy { config.text("problem_type") == "multi_label_classification" }

    /** How many tokens the model takes: the least its files name, else [UNKNOWN_LIMIT]. RoBERTa and its kin count places from 2 */
    private val limit: Int by lazy {
        val named = tokenizerConfig.number("model_max_length")
        val places = (config.number("max_position_embeddings") ?: config.number("n_positions"))
            ?.let { if (config.text("model_type") in PLACES_FROM_TWO) it - 2 else it }
        val fixed = inputs().firstOrNull { it.name.startsWith("input_ids") }?.shape?.getOrNull(1)
        listOfNotNull(named, places, fixed).filter { it in 1..1_000_000 }.minOrNull()?.toInt() ?: UNKNOWN_LIMIT
    }

    /** The word its tokenizer reads as the masked one, as its files spell it: `[MASK]`, `<mask>` */
    private val maskWord: String? by lazy {
        fun of(o: JsonObject?) = when (val m = o?.get("mask_token")) {
            is JsonPrimitive -> m.contentOrNull
            is JsonObject -> m.text("content")
            else -> null
        }?.takeIf { it.isNotBlank() }
        of(tokenizerConfig) ?: of(json("special_tokens_map.json"))
            ?: tokenizerFile?.let { f -> listOf("<mask>", "[MASK]", "<|mask|>").firstOrNull { ModelText.mentions(f, "\"$it\"") } }
    }

    /** Whether it fills a masked word, as far as its config and what it says it gives ([outputs]) tell */
    val fills: Boolean get() = head?.let { h ->
        !h.causal && outputs().let { all -> all.isEmpty() || all.first().let { "logits" in it.name || it.shape?.lastOrNull() == h.vocab.toLong() } }
    } == true

    /** Whether it finds a question's answer in a text: it gives where one starts and where it ends */
    val finds: Boolean get() = outputs().map { it.name.lowercase() }.let { all ->
        (all.any { "start" in it } && all.any { "end" in it }) ||
            (all.size != 1 && (config?.get("architectures") as? JsonArray)?.any { (it as? JsonPrimitive)?.contentOrNull.orEmpty().endsWith("ForQuestionAnswering") } == true)
    }

    /** [text] in ids: by the tokenizer beside the model, else by [own]; cut to what the model takes, which the console says.
     * [about] is a second text, read as a pair with the first */
    fun read(text: String, own: ((String) -> LongArray)? = null, about: String? = null): TextIn {
        require(about == null || hasTokenizer) { ModelText.noTokenizer(name, homes) + "; two texts can't be given as ids of your own" }
        val whole = if (!hasTokenizer) TextIn((own ?: throw IllegalArgumentException(ModelText.noTokenizer(name, homes)))(text))
        else tokenizer!!.run { if (about == null) encode(text) else encode(text, about) }.let { e ->
            if (e.exceedMaxLength()) logInternal("$name: the text is longer than the ${e.ids.size} tokens its tokenizer.json keeps, the rest is not read", LogLevel.INFO)
            TextIn(e.ids, e.attentionMask, e.typeIds ?: LongArray(e.ids.size), e.tokens.toList())
        }
        if (whole.ids.size <= limit) return whole
        logInternal("$name: the text has ${whole.ids.size} tokens and the model takes $limit, the rest is not read", LogLevel.INFO)
        return TextIn(ModelText.fitted(whole.ids, limit), ModelText.fitted(whole.mask, limit), ModelText.fitted(whole.types, limit), whole.tokens.take(limit - 1) + whole.tokens.last())
    }

    fun decode(ids: LongArray): String = tokenizer?.decode(ids, true) ?: ids.joinToString(" ")

    /** The lines [text] is answered with, [run] giving the model's tensors; none for a text without tokens. [about]: the text a question is about, or the one to compare with */
    fun inference(text: String, own: ((String) -> LongArray)? = null, about: String? = null, run: (TextIn) -> Map<String, OnnxTensor>): List<String> {
        if (finds && hasTokenizer) return found(text, about, run)
        val read = read(text, own, about)
        if (read.ids.isEmpty()) return emptyList<String>().also { logInternal("$name answered nothing: the text is empty") }
        return run(read).reading { out -> lines(text, read, out, own, about, run) }
    }

    private fun lines(text: String, read: TextIn, out: Map<String, OnnxTensor>, own: ((String) -> LongArray)?, about: String?, run: (TextIn) -> Map<String, OnnxTensor>): List<String> {
        val first = floats(out) ?: return out.map { (output, t) -> "$output ${t.line()}" }
        val width = first.shape.lastOrNull()?.toInt() ?: 0
        if (about != null && (first.shape.size > 2 || isVector(first)))
            throw UnsupportedOperationException("$name takes one text: about is for a model that answers from a text, or scores two together")
        return when {
            first.shape.size == 3 && tags(first) -> ModelText.tokenLabels(read.tokens, first.floats(), width, labels)
            first.shape.size == 3 && speaks(first) ->
                if (head?.causal == false) filled(text, read, first, own, run)
                // It writes on only as far as the model takes tokens
                else ModelText.languageAnswer(rows(first, read), read.ids, head?.eos.orEmpty(), ::decode) { ids -> if (ids.size > limit) null else run(TextIn(ids)).reading { o -> floats(o)?.let { row(it, ids.size - 1) } } }
            first.shape.size == 3 || isVector(first) -> listOf("${vectorLine(width)}; answer(text, embed = { v -> … }) gives it")
            first.shape.size <= 2 -> ModelText.classScores(first.floats(), labels, alone, "logit" in first.name)
            else -> listOf("${first.name} ${first.tensor.line()}")
        }
    }

    /**
     * [text] as one vector: the sentence's when the model gives it, else its words' pooled as the repo's
     * `1_Pooling/config.json` says (their mean without one). Of length 1, unless the repo's `modules.json` leaves that out
     */
    fun vector(text: String, own: ((String) -> LongArray)? = null, run: (TextIn) -> Map<String, OnnxTensor>): FloatArray {
        val read = read(text, own)
        require(read.ids.isNotEmpty()) { "the text is empty, it has no vector" }
        return run(read).reading { all -> vector(read, all.map { (output, t) -> Output(output, t) }.filter { it.tensor.isFloat }) }
    }

    private fun vector(read: TextIn, out: List<Output>): FloatArray {
        val vector = out.firstOrNull { it.shape.size == 2 && "embed" in it.name.lowercase() }?.floats()
            ?: out.firstOrNull { it.shape.size == 3 && !tags(it) && !speaks(it) }?.let { pooled(rows(it, read), read.mask) }
            ?: out.firstOrNull { it.shape.size == 2 && isVector(it) }?.floats()
            ?: throw IllegalArgumentException("$name gives ${out.joinToString { "${it.name} ${it.shape}" }}, which is no vector of a text; answer(text) says what it answers")
        return if (normalizes) unit(vector) else vector
    }

    fun vectorLine(width: Int): String = "vector of $width numbers"

    /** A label a token: as wide as the labels are many, or logits too few for a vocabulary or a vector (some exports call hidden states logits) */
    private fun tags(t: Output): Boolean = t.shape.last().toInt().let { w -> w == labels.size || ("logits" in t.name && w < LEAST_VECTOR && !speaks(t)) }

    /** A score for every word of the vocabulary a token */
    private fun speaks(t: Output): Boolean = t.shape.last().toInt().let { w -> w != labels.size && ModelText.isLanguageLogits(t.name, w, head) }

    /** Whether a [1, n] output is a vector and not scores: by its name, or too wide for the labels there are */
    private fun isVector(t: Output): Boolean {
        if (t.shape.size != 2) return false
        val said = t.name.lowercase()
        val width = t.shape.last().toInt()
        return listOf("embed", "pool", "hidden").any { it in said } || (width >= LEAST_VECTOR && width != labels.size && listOf("logit", "prob", "score").none { it in said })
    }

    /** One output of a run: the [tensor] and the name the model gives it, by which its kind is told */
    private class Output(val name: String, val tensor: OnnxTensor) {
        val shape: List<Long> = tensor.shape
        private val values by lazy { tensor.floats() }
        /** Its numbers, copied out once */
        fun floats(): FloatArray = values
    }

    private fun floats(out: Map<String, OnnxTensor>): Output? = out.entries.firstOrNull { it.value.isFloat }?.let { Output(it.key, it.value) }

    private fun row(t: Output, at: Int): FloatArray? {
        val width = t.shape.last().toInt()
        return if ((at + 1) * width > t.floats().size) null else t.floats().copyOfRange(at * width, (at + 1) * width)
    }

    /** The rows of the text's own tokens; a model of a fixed length gives more */
    private fun rows(t: Output, read: TextIn): List<FloatArray> = read.ids.indices.mapNotNull { row(t, it) }

    // The answer in a text

    /**
     * Where [text] tells the answer to a question: up to [FOUND] places, the likeliest first, as "Berlin:0.97" in the
     * words of the text. Scored as Python's pipeline does it, the place before the text standing for "it doesn't say". A
     * text longer than the model takes is read in parts that overlap, and the best of all of them counts. Without
     * [about], [text] is the question and the text after it
     */
    private fun found(text: String, about: String?, run: (TextIn) -> Map<String, OnnxTensor>): List<String> {
        if (text.isBlank()) return emptyList<String>().also { logInternal("$name answered nothing: the text is empty") }
        val (question, from) = if (about != null) text.trim() to about else QUESTION.matchEntire(text)?.destructured?.let { (q, t) -> q to t }
            ?: throw IllegalArgumentException("$name finds an answer in a text: answer(\"Where does Anna live?\", about = \"Anna lives in Berlin.\")")
        val uncut = uncutOnce.value!!
        val e = uncut.encode(question, from)
        val special = e.specialTokenMask
        // The question's own tokens, then what stands between the two
        var first = special.indexOfFirst { it == 0L }.coerceAtLeast(0) + uncut.encode(question, false, false).ids.size
        while (first < special.size && special[first] == 1L) first++
        val end = special.indexOfLast { it == 0L } + 1
        if (first >= end) return emptyList<String>().also { logInternal("$name answered nothing: the text to look in is empty") }
        // As long as Python's pipeline reads, which these models are trained on; a long question gets all the model takes
        val takes = if (first < PART / 2) minOf(limit, PART) else limit
        val room = takes - first - (special.size - end)
        require(room >= LEAST_ROOM) { "$name takes $limit tokens and the question alone has $first; ask a shorter one" }
        val overlap = minOf(OVERLAP, room / 2)
        val starts = generateSequence(first) { (it + room - overlap).takeIf { _ -> it + room < end } }.toList()
        if (starts.size > 1) logInternal("$name: the text is read in ${starts.size} parts of up to $takes tokens", LogLevel.INFO)
        val spots = ArrayList<Spot>()
        var silent = 1f
        for (start in starts) {
            val until = minOf(start + room, end)
            val at = ((0 until first) + (start until until) + (end until special.size)).toIntArray()
            fun of(all: LongArray) = LongArray(at.size) { all[at[it]] }
            val out = run(TextIn(of(e.ids), of(e.attentionMask), of(e.typeIds), at.map { e.tokens[it] }))
                .reading { all -> all.map { (output, t) -> Output(output, t) }.filter { it.tensor.isFloat && it.shape.size == 2 }.onEach { it.floats() } }
            fun side(word: String, place: Int) = (out.firstOrNull { word in it.name.lowercase() } ?: out.getOrNull(place))?.floats()
                ?: throw IllegalStateException("$name gives ${out.joinToString { "${it.name} ${it.shape}" }}, not where an answer starts and ends")
            // Only the text's own places count, and the first of all: the model points there when the text doesn't say
            fun likely(all: FloatArray) = ModelText.softmax(FloatArray(until - start + 1) { if (it == 0) all[0] else all[first + it - 1] })
            val (opens, closes) = likely(side("start", 0)) to likely(side("end", 1))
            silent = minOf(silent, opens[0] * closes[0])
            for (a in 1 until opens.size) for (b in a until minOf(a + LONGEST, closes.size)) spots += Spot(start + a - 1, start + b - 1, opens[a] * closes[b])
            spots.sortByDescending { it.score }
            if (spots.size > KEPT) spots.subList(KEPT, spots.size).clear()
        }
        if (silent > spots.first().score) logInternal("$name: the text doesn't seem to answer \"$question\"", LogLevel.INFO)
        return spots.map { it to words(e, from, it, first, end) }.filter { it.second.isNotEmpty() }.distinctBy { it.second }.take(FOUND).map { (spot, said) -> "$said:${spot.score}" }
    }

    /** An answer from one token to another, both in it */
    private class Spot(val from: Int, val to: Int, val score: Float)

    /** The text of [spot] in [text], its first and last word whole: a word is several tokens, and the model may point into one */
    private fun words(e: ai.djl.huggingface.tokenizers.Encoding, text: String, spot: Spot, first: Int, end: Int): String {
        val spans = e.charTokenSpans
        // Places are counted in code points
        fun at(points: Int) = text.offsetByCodePoints(0, points)
        fun char(token: Int, last: Boolean) = spans[token]?.takeIf { it.end > it.start }?.let { if (last) text.codePointBefore(at(it.end)) else text.codePointAt(at(it.start)) }
        fun joins(a: Int, b: Int) = e.wordIds[a] == e.wordIds[b] && listOf(char(a, true), char(b, false)).all { it != null && Character.isLetterOrDigit(it) }
        var from = spot.from
        var to = spot.to
        while (from > first && joins(from - 1, from)) from--
        while (to < end - 1 && joins(to, to + 1)) to++
        val open = spans[from] ?: return ""
        val close = spans[to] ?: return ""
        return if (close.end <= open.start) "" else text.substring(at(open.start), at(close.end)).trim()
    }

    // The masked word

    /**
     * The likeliest words at the mask. A text without the model's own mask is helped first: another model's mask or a
     * blank (`___`) becomes this one's, and without either the word after the text is guessed, which counts only when the
     * model is [SURE] of it. Else it asks for the mask, by the name this model knows
     */
    private fun filled(text: String, read: TextIn, first: Output, own: ((String) -> LongArray)?, run: (TextIn) -> Map<String, OnnxTensor>): List<String> {
        maskAt(read)?.let { at -> row(first, at)?.let { return words(it) } }
        val mask = maskWord ?: throw IllegalArgumentException("$name fills a masked word, and neither its tokenizer_config.json nor its tokenizer.json names the mask")
        require(mask !in text) { "$name takes $limit tokens and the $mask comes after them; shorten the text before it" }
        fun at(put: String): FloatArray? = read(put, own).let { r -> maskAt(r)?.let { at -> run(r).reading { o -> floats(o)?.let { row(it, at) } } } }
        val respelled = BLANKS.replace(text, Regex.escapeReplacement(mask))
        if (respelled != text) at(respelled)?.let { return words(it) }
        val end = text.trimEnd().trimEnd('.', '!', '?', '…', ',', ':').trimEnd()
        if (end.isNotEmpty()) at("$end $mask.")?.let { found ->
            if ((ModelText.softmax(found).maxOrNull() ?: 0f) >= SURE) return words(found).also { logInternal("$name: the text has no $mask, the word after it was guessed", LogLevel.INFO) }
        }
        throw IllegalArgumentException("$name fills a masked word: put $mask where it is missing, as in \"The capital of France is $mask.\"")
    }

    private fun maskAt(read: TextIn): Int? {
        val id = config.number("mask_token_id")
        return read.tokens.indices.firstOrNull { i -> (maskWord != null && read.tokens[i].trim(' ', '▁', 'Ġ') == maskWord) || read.ids[i] == id }
    }

    private fun words(row: FloatArray): List<String> = ModelText.likeliest(row, ::decode)

    // The vector

    private val pooling: JsonObject? by lazy { json("1_Pooling/config.json") }
    private val normalizes: Boolean by lazy { ModelText.find(homes, "modules.json")?.let { ModelText.mentions(it, "Normalize") } ?: true }

    private fun pooled(rows: List<FloatArray>, mask: LongArray): FloatArray {
        val read = rows.filterIndexed { i, _ -> mask.getOrElse(i) { 1L } == 1L }.ifEmpty { rows }
        val width = read.first().size
        fun on(key: String) = pooling.text("pooling_mode_$key") == "true"
        val parts = buildList {
            if (on("cls_token") || pooling.text("pooling_mode") == "cls") add(read.first())
            if (on("max_tokens") || pooling.text("pooling_mode") == "max") add(FloatArray(width) { j -> read.maxOf { it[j] } })
            if (on("lasttoken") || pooling.text("pooling_mode") == "lasttoken") add(read.last())
            if (isEmpty() || on("mean_tokens")) add(FloatArray(width) { j -> (read.sumOf { it[j].toDouble() } / read.size).toFloat() })
        }
        return if (parts.size == 1) parts.single() else parts.reduce { a, b -> a + b }
    }

    private fun unit(v: FloatArray): FloatArray = sqrt(v.sumOf { it.toDouble() * it }).let { l -> if (l == 0.0) v else FloatArray(v.size) { (v[it] / l).toFloat() } }

    // The files

    private fun json(file: String): JsonObject? = ModelText.find(homes, file)?.let { f -> runCatching { Json.parseToJsonElement(f.readText()).jsonObject }.getOrNull() }

    private fun JsonObject?.text(key: String): String? = (this?.get(key) as? JsonPrimitive)?.contentOrNull

    private fun JsonObject?.number(key: String): Long? = text(key)?.toDoubleOrNull()?.toLong()

    /** Whether [file] names a length of its own to cut at; it says so in its first lines, and may be 34 MB long */
    private fun cutsItself(file: File): Boolean =
        file.inputStream().use { String(it.readNBytes(4096)) }.let { Regex("\"truncation\"\\s*:\\s*\\{").containsMatchIn(it) }

    /** Native, and nothing else gives it back; one never asked for isn't opened to be closed */
    override fun close() {
        if (uncutOnce.isInitialized()) uncutOnce.value?.let { if (it !== tokenizer) runCatching { it.close() } }
        if (tokenizerOnce.isInitialized()) runCatching { tokenizer?.close() }
    }

    private companion object {
        const val UNKNOWN_LIMIT = 512

        // One text at a time needs none of a tokenizer.json's own padding (to a multiple of 8): a model without a mask would read it as text
        val UNPADDED = mapOf("padding" to "false")
        const val LEAST_VECTOR = 64
        const val SURE = 0.3f

        // An answer found in a text: how many are given, how many tokens one has at most, how many are looked at, how
        // many tokens two parts of a long text share, and how many of the text a question has to leave room for
        const val FOUND = 3
        const val LONGEST = 30
        const val KEPT = 50
        const val OVERLAP = 128
        const val PART = 384
        const val LEAST_ROOM = 8

        /** A question and, after its question mark or on the next line, the text it is about */
        val QUESTION = Regex("\\s*(\\S.*?)(?:\\s*\\n|(?<=[?؟])\\s+|(?<=？))\\s*(\\S[\\s\\S]*)")
        val BLANKS = Regex("\\[mask]|<mask>|<\\|mask\\|>|\\[blank]|_{3,}", RegexOption.IGNORE_CASE)
        val PLACES_FROM_TWO = setOf("roberta", "xlm-roberta", "xlm-roberta-xl", "camembert", "mpnet", "longformer", "data2vec-text", "ibert")
    }
}
