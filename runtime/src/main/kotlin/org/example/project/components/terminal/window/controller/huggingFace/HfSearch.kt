package org.example.project.components.terminal.window.controller.huggingFace

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.longOrNull

/**
 * What a search looks for by format, and which repos it keeps of what the Hub answers. Every [HfFormat] is one
 * ([SingleFormat], made for each by [allSearchFormats]), so a new format is searchable with nothing added here;
 * besides them, no format filter at all ([AnyFormat], the default: every type of model, each format marked with whether
 * initMod runs it) or only the formats initMod runs ([AllSupported]).
 */
interface HfSearchFormat {
    /** What the page shows */
    val label: String

    /** What a script or the command line writes for it */
    val key: String

    /** The Hub tags one search asks for, one request each, merged; [NO_FILTER] for a search with none. Only the search reads it */
    val hubTags: List<String>

    /** Whether [result] is kept: one with a file it asks for, or one whose files the Hub did not list (the page says to check them) */
    fun keeps(result: HfSearchResult): Boolean

    /** Whether a script or the command line names it by [word] (trimmed, lower case): its key or label; an implementation adds its own other words */
    fun isNamed(word: String): Boolean = key == word || label.lowercase() == word

    /** The models of one [format]; TorchScript has no tag of its own, so it asks for `pytorch` and keeps the repos with a `.pt` or `.pth` */
    data class SingleFormat(private val format: HfFormat) : HfSearchFormat {
        override val label get() = format.label
        override val key get() = format.key
        override val hubTags get() = format.searchTags
        override fun keeps(result: HfSearchResult) = !result.filesKnown || format in result.formats
        override fun isNamed(word: String) = super.isNamed(word) || word in format.aliases
    }

    /** Only the formats initMod opens: each one's tags asked and merged, the repos with none of them left out */
    object AllSupported : HfSearchFormat {
        private val aliases = setOf("all-supported", "runnable")
        override val label = "Supported only"
        override val key = "supported"
        override val hubTags get() = HfFormat.supportedFormats.flatMap { it.searchTags }.distinct()
        override fun keeps(result: HfSearchResult) = !result.filesKnown || result.formats.any { it.supported }
        override fun isNamed(word: String) = super.isNamed(word) || word in aliases
    }

    /** No format filter, the default: every repo with a model file of any type, supported or foreign */
    object AnyFormat : HfSearchFormat {
        private val aliases = setOf("every", "any", "any-format", "everything", "foreign", "")
        override val label = "All formats"
        override val key = "all"
        override val hubTags = listOf(NO_FILTER)
        override fun keeps(result: HfSearchResult) = !result.filesKnown || result.formats.isNotEmpty()
        override fun isNamed(word: String) = super.isNamed(word) || word in aliases
    }

    companion object {
        /** The tag of a search with no format filter; HfHub leaves the filter out for it */
        internal const val NO_FILTER = ""

        /** Every search there is: all formats (the default), only the supported ones, then one per format */
        val allSearchFormats: List<HfSearchFormat> get() = listOf(AnyFormat, AllSupported) + HfFormat.allFormats.map(::SingleFormat)

        /** The search a script or the command line names by its key, label or another word for it, any case; null for none */
        fun fromScriptName(text: String): HfSearchFormat? {
            val word = text.trim().lowercase()
            return allSearchFormats.firstOrNull { it.isNamed(word) }
        }
    }
}

/**
 * What a search looks for besides a format: the Hub's task (its `pipeline_tag`), so that a text-to-speech model or a
 * classifier with its labels is found as such, not only by a word of its name. A new task is one more
 * [HfPipelineTask], added to [allSearchKinds]
 */
interface HfSearchKind {
    val label: String

    /** The Hub's `pipeline_tag` it asks for; null for any task */
    val pipelineTag: String?

    /** What a script may write for it besides the tag and the label (tts, ner, embeddings) */
    val aliases: Set<String>

    companion object {
        val ANY: HfSearchKind = HfPipelineTask("Any task", null, "any", "all", "")
        val TEXT_CLASSIFICATION: HfSearchKind = HfPipelineTask("Text classification", "text-classification", "classification", "classifier", "labels", "sentiment", "intent")
        val TOKEN_CLASSIFICATION: HfSearchKind = HfPipelineTask("Token classification", "token-classification", "ner", "entities", "tokens")
        val FEATURE_EXTRACTION: HfSearchKind = HfPipelineTask("Feature extraction", "feature-extraction", "embedding", "embeddings", "encoder", "sentence-similarity")
        val TEXT_GENERATION: HfSearchKind = HfPipelineTask("Text generation", "text-generation", "generation", "llm", "chat")
        val TEXT_TO_SPEECH: HfSearchKind = HfPipelineTask("Text to speech", "text-to-speech", "tts", "speech", "voice")
        val SPEECH_RECOGNITION: HfSearchKind = HfPipelineTask("Speech recognition", "automatic-speech-recognition", "asr", "transcription", "whisper", "speech-to-text", "stt")
        val AUDIO_CLASSIFICATION: HfSearchKind = HfPipelineTask("Audio classification", "audio-classification", "audio")
        val IMAGE_CLASSIFICATION: HfSearchKind = HfPipelineTask("Image classification", "image-classification", "image", "vision")

        val allSearchKinds: List<HfSearchKind> = listOf(
            ANY, TEXT_CLASSIFICATION, TOKEN_CLASSIFICATION, FEATURE_EXTRACTION, TEXT_GENERATION,
            TEXT_TO_SPEECH, SPEECH_RECOGNITION, AUDIO_CLASSIFICATION, IMAGE_CLASSIFICATION,
        )

        /** A task as a script writes it: its tag (text-to-speech), its label (Text to speech) or a word for it (tts); null for anything else */
        fun fromTaskName(text: String): HfSearchKind? {
            val t = text.trim().lowercase().replace(Regex("[\\s_]+"), "-")
            return allSearchKinds.firstOrNull { k -> k.pipelineTag == t || k.label.lowercase().replace(' ', '-') == t || t in k.aliases }
        }

        /** A pipeline tag as the page says it: "Text to speech" for text-to-speech, any other tag with its hyphens made spaces */
        fun labelForPipelineTag(tag: String?): String? = tag?.let { t ->
            allSearchKinds.firstOrNull { it.pipelineTag == t }?.label ?: t.replace('-', ' ').replaceFirstChar { c -> c.uppercase() }
        }
    }
}

/** One of the Hub's tasks, by its [pipelineTag] */
data class HfPipelineTask(override val label: String, override val pipelineTag: String?, override val aliases: Set<String>) : HfSearchKind {
    constructor(label: String, pipelineTag: String?, vararg aliases: String) : this(label, pipelineTag, aliases.toSet())
}

/**
 * One repo the search found: its id, its task (the Hub's pipeline_tag), downloads, likes and the formats it has that
 * run here. With [filesKnown] they are read off its files; without (the Hub did not list them) they come from its tags
 * alone, and the page says to check the files.
 */
data class HfSearchResult(val id: String, val task: String?, val downloads: Long, val likes: Long, val formats: Set<HfFormat>, val filesKnown: Boolean)

/** A page of results, and where each tag's next page starts; [more] while any has one */
data class HfSearchPage(val results: List<HfSearchResult>, val cursors: Map<String, String> = emptyMap()) {
    val more: Boolean get() = cursors.isNotEmpty()
}

/** The search's answers read, and sorted into what a format asks for */
object HfSearchJson {
    private val json = Json { ignoreUnknownKeys = true }

    /** The rows of `/api/models?…`: a list of repos, each with its siblings when `full=true` was asked */
    fun results(text: String): List<HfSearchResult> {
        val rows = runCatching { json.parseToJsonElement(text) }.getOrNull() as? JsonArray
            ?: throw HfException(HfProblem.SERVER, "Hugging Face did not answer the search with a list; try again in a while")
        return rows.mapNotNull { e ->
            val o = e as? JsonObject ?: return@mapNotNull null
            val id = o.string("id") ?: o.string("modelId") ?: return@mapNotNull null
            val siblings = (o["siblings"] as? JsonArray)?.mapNotNull { (it as? JsonObject)?.string("rfilename") }
            val formats = siblings?.let { s -> HfListing.fromRepoFiles(s.map { HfFile(it, null) }).candidates.map { it.format }.toSet() }
                // From the tags alone, the ones that say a format by themselves (HfFormat.definingTag): tf and pytorch could be either kind, so they don't count
                ?: (o["tags"] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull?.let(HfFormat::fromDefiningTag) }.toSet()
            HfSearchResult(id, o.string("pipeline_tag"), o.long("downloads"), o.long("likes"), formats, filesKnown = siblings != null)
        }
    }

    /** The answers of each tag as one list: each repo once, the most downloaded first */
    fun merge(pages: List<List<HfSearchResult>>, format: HfSearchFormat): List<HfSearchResult> =
        pages.flatten().filter(format::keeps).sortedByDescending { it.downloads }.distinctBy { it.id }

    private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull
    private fun JsonObject.long(key: String): Long = (this[key] as? JsonPrimitive)?.longOrNull ?: 0
}

/**
 * The search as the form runs it: typing waits [debounceMs] before it asks, a new ask cancels the one before (its
 * request too, so a slow answer to old text never shows), and [more] fetches the next page of every tag that has one.
 * [search] asks the Hub (tests hand in their own).
 */
class HfSearchRunner(
    private val scope: CoroutineScope,
    private val debounceMs: Long = 300,
    private val search: suspend (String, HfSearchFormat, HfSearchKind, Map<String, String>?) -> HfSearchPage,
) {
    data class State(
        val text: String = "",
        val format: HfSearchFormat = HfSearchFormat.AnyFormat,
        val kind: HfSearchKind = HfSearchKind.ANY,
        val results: List<HfSearchResult> = emptyList(),
        val more: Boolean = false,
        val searching: Boolean = false,
        val problem: String? = null,
        /** An answer came for this text and format: an empty list then means nothing matched, not "not asked yet" */
        val answered: Boolean = false,
    )

    private val state = MutableStateFlow(State())
    val current: StateFlow<State> = state.asStateFlow()
    private var job: Job? = null
    private var cursors: Map<String, String> = emptyMap()

    fun ask(text: String, format: HfSearchFormat, kind: HfSearchKind = HfSearchKind.ANY) {
        job?.cancel()
        cursors = emptyMap()
        state.value = State(text, format, kind, searching = true)
        job = scope.launch {
            delay(debounceMs)
            run(text, format, kind, null)
        }
    }

    fun more() {
        val s = state.value
        if (!s.more || s.searching) return
        job?.cancel()
        val from = cursors
        state.value = s.copy(searching = true, problem = null)
        job = scope.launch { run(s.text, s.format, s.kind, from) }
    }

    private suspend fun run(text: String, format: HfSearchFormat, kind: HfSearchKind, from: Map<String, String>?) {
        try {
            val page = search(text, format, kind, from)
            cursors = page.cursors
            val shown = if (from == null) page.results else (state.value.results + page.results).distinctBy { it.id }
            state.value = State(text, format, kind, shown, page.more, searching = false, answered = true)
        } catch (e: CancellationException) {
            throw e
        } catch (e: HfException) {
            state.value = state.value.copy(searching = false, problem = e.message, answered = true)
        } catch (e: Exception) {
            state.value = state.value.copy(searching = false, problem = "The search stopped: ${e.message ?: e.javaClass.simpleName}", answered = true)
        }
    }
}

/**
 * `huggingFace` in a script, beside `huggingFace("owner/repo")`, which brings one in: huggingFace.search("bert") finds
 * models of the Hub of every type, foreign formats too, huggingFace.search("bert", format = "onnx") those of one format,
 * format = "supported" those initMod runs, and huggingFace.search("", task = "text-to-speech") the ones of a task. [say] prints at
 * the script's info level.
 */
class HuggingFaceScript(private val say: (String) -> Unit) {
    /**
     * The repo ids of up to [limit] models matching [text], the most downloaded first, in [format]: all, the default,
     * for every type of model; supported for only those initMod runs; or one format, onnx, torchscript, tensorflow,
     * tflite, or safetensors, pytorch-weights, gguf, keras, which initMod does not run yet and of [task] (the Hub's pipeline tag, such as text-to-speech or
     * text-classification, a word for it such as tts or ner, or any, the default); each found one is printed with its
     * task, downloads and formats. Blank [text] lists the most downloaded of the format and task. Pass an id to
     * huggingFace("…") to bring it in
     */
    fun search(text: String = "", format: String = "all", limit: Int = 20, task: String = "any"): List<String> {
        val f = HfSearchFormat.fromScriptName(format) ?: throw HfException(HfProblem.BAD_INPUT, "huggingFace.search: format is ${HfSearchFormat.allSearchFormats.joinToString { it.key }}, not \"$format\"")
        val k = HfSearchKind.fromTaskName(task) ?: throw HfException(HfProblem.BAD_INPUT, "huggingFace.search: task is a Hugging Face task, ${HfSearchKind.allSearchKinds.mapNotNull { it.pipelineTag }.joinToString()} or any, not \"$task\"")
        val page = runBlocking { HfImports.search(text, f, k, null, limit.coerceIn(1, 100)) }
        val found = page.results.take(limit)
        if (found.isEmpty()) say("huggingFace.search: nothing on Hugging Face matches \"$text\" in ${f.label}" + (k.pipelineTag?.let { " for ${k.label.lowercase()}" } ?: ""))
        found.forEach { r -> say("${r.id} · ${describe(r)}") }
        return found.map { it.id }
    }

    companion object {
        /** "Text classification · 1.2M downloads · 34 likes · ONNX, TFLite"; a foreign format says it is not supported yet */
        fun describe(r: HfSearchResult): String = listOfNotNull(
            HfSearchKind.labelForPipelineTag(r.task),
            "${count(r.downloads)} downloads",
            "${count(r.likes)} likes",
            if (r.filesKnown) r.formats.sortedBy { it.importRank }.joinToString { it.shown }.ifEmpty { null } else "Check the files",
        ).joinToString(" · ")

        fun count(n: Long): String = when {
            n >= 1_000_000 -> "%.1fM".format(java.util.Locale.US, n / 1_000_000.0)
            n >= 1_000 -> "%.1fK".format(java.util.Locale.US, n / 1_000.0)
            else -> n.toString()
        }
    }
}
