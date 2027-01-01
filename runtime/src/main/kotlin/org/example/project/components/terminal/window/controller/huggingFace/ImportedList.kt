package org.example.project.components.terminal.window.controller.huggingFace

import org.example.project.util.deleteTree
import org.example.project.util.treeFiles
import org.example.project.components.terminal.window.controller.modelLoaders.imported.QuantizedVersions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.example.project.amp.AmpModelName
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.util.bytes
import java.io.File
import java.net.http.HttpClient

/** A file of an imported model, by its path in the repo, its size on disk and its SHA-256 (null in an import from before they were kept) */
@Serializable
data class ImportedFile(val path: String, val size: Long, val sha256: String? = null)

/**
 * `AMP/models/<type>/<name>/source.json`: where the model came from. The keys are a contract with initModel, which
 * opens the folder in [format] (`onnx`, `torchscript`, `tensorflow` or `tflite`). [task] is the Hub's pipeline tag
 * (text-classification, text-to-speech…) and [labels] what its `config.json` says it answers with, so the page can
 * say both without opening the model; a `source.json` from before has neither.
 */
@Serializable
data class ImportedSource(
    val source: String = "huggingface",
    val repo: String,
    val revision: String,
    val format: String,
    val files: List<ImportedFile>,
    val downloadedAt: String,
    val task: String? = null,
    val labels: List<String> = emptyList(),
)

/** A model folder under `AMP/models/<type>` as the Models page lists it; [source] is null for a folder put there by hand */
data class ImportedModel(val name: String, val dir: File, val source: ImportedSource?, val format: HfFormat?, val bytes: Long) {
    /** Its type's folder: `onnx`, `ptdPte`, ... (`imported` while it is not sorted) */
    val type: String get() = dir.parentFile.name

    /** The Hub's task, as the page says it: "Text to speech"; null for a model whose source says none */
    val task: String? get() = HfSearchKind.labelForPipelineTag(source?.task)
    val labels: List<String> get() = source?.labels.orEmpty()

    /** Found by its name, repo, format, task or one of its labels */
    fun matches(query: String): Boolean {
        val q = query.trim().lowercase()
        return q.isEmpty() || name.lowercase().contains(q) || source?.repo?.lowercase()?.contains(q) == true || format?.label?.lowercase()?.contains(q) == true ||
            task?.lowercase()?.contains(q) == true || source?.task?.contains(q) == true || labels.any { it.lowercase().contains(q) }
    }
}

/** The models of `AMP/models/<type>` (and `imported/`, before they are sorted): listed, read, removed. Their folders are made by [HfHub.download] and convertModel */
object ImportedList {
    const val SOURCE = "source.json"
    private const val INCOMING = ".incoming"
    private val json = Json { prettyPrint = true; encodeDefaults = true; ignoreUnknownKeys = true }

    /** Every model folder, by name whatever its case; `.incoming` and other dot folders are downloads under way, not models */
    fun list(folders: ModelFolders): List<ImportedModel> =
        (folders.typed + folders.imported).flatMap { it.listFiles { f -> f.isDirectory && !f.name.startsWith(".") }.orEmpty().toList() }
            .sortedWith(compareBy(String.CASE_INSENSITIVE_ORDER) { it.name })
            .map { dir ->
                val source = read(dir)
                val format = HfFormat.fromSourceKey(source?.format) ?: guessFormat(dir)
                ImportedModel(dir.name, dir, source, format, source?.files?.sumOf { it.size } ?: dir.treeFiles().sumOf { it.length() })
            }

    /** The `source.json` of a model folder, null when it has none or it can't be read */
    fun read(dir: File): ImportedSource? = File(dir, SOURCE).takeIf { it.isFile }?.let { f -> runCatching { json.decodeFromString(ImportedSource.serializer(), f.readText()) }.getOrNull() }

    fun write(dir: File, source: ImportedSource) {
        File(dir, SOURCE).writeText(json.encodeToString(ImportedSource.serializer(), source))
    }

    /** Whether [model]'s name is taken in its AMP: a model of any kind of that name, see [ModelFolders.modelExists] */
    fun has(model: AmpModelName): Boolean = model.folders.modelExists(model.name)

    /**
     * The model [model] names, brought in from the Hub (imported, text or speech), checked against its `source.json`: every
     * file there, of the size and SHA-256 it came with. Empty when it is whole; else one line per file that is not.
     * Null when AMP has no such model or it has no `source.json` (a folder put there by hand) to check by
     */
    fun verify(model: AmpModelName): List<String>? {
        val dir = model.folders.modelDir(model.name)?.takeIf { it.isDirectory } ?: return null
        val source = read(dir) ?: return null
        return HfVerify.verify(dir, source)
    }

    /** Where [name] comes in while it downloads */
    fun stagingOf(folders: ModelFolders, name: String): File = File(File(folders.imported, INCOMING), name)

    /** Throws away what a download of [name] left in `.incoming`: a cancel means nothing of it is wanted */
    fun discard(folders: ModelFolders, name: String) {
        if (safe(name)) stagingOf(folders, name).deleteTree()
    }

    /** What the last [delete] removed */
    @Volatile var lastDeleted: List<File> = emptyList()
        private set

    /** Removes every folder of [name] among the types (the model and what was converted from it); false when there is none or not all of it could go */
    fun delete(folders: ModelFolders, name: String): Boolean {
        if (!safe(name)) return false
        val dirs = folders.typesOf(name).map { it.second } + listOf(File(folders.imported, name)).filter { it.isDirectory }
        if (dirs.isEmpty()) return false
        val gone = dirs.filter { it.deleteTree() }
        gone.forEach { folders.logChange("deleted  ${it.parentFile.name}/$name") }
        lastDeleted = gone
        return gone.size == dirs.size
    }

    private fun safe(name: String) = name.isNotBlank() && name != "." && name != ".." && '/' !in name && '\\' !in name

    private fun guessFormat(dir: File): HfFormat? {
        val files = dir.treeFiles().map { HfFile(it.relativeTo(dir).invariantSeparatorsPath, it.length()) }.toList()
        return HfListing.fromRepoFiles(files).defaultPick()?.format
    }
}

/**
 * Downloads from the Hub for the whole app, apart from any page: the Models page starts one with [start] and follows
 * [current], which outlives the page, so going to the sandbox and back leaves a download running. A script brings one
 * in with [ensure], on its own thread. One name downloads once at a time, whoever asked.
 */
object HfImports {
    sealed interface State {
        val name: String
        val repo: String
    }
    data class Running(override val name: String, override val repo: String, val progress: HfProgress? = null) : State
    data class Done(override val name: String, override val repo: String, val format: HfFormat, val bytes: Long, val place: String = "AMP/models/$name") : State
    data class Failed(override val name: String, override val repo: String, val problem: HfProblem, val message: String) : State
    data class Cancelled(override val name: String, override val repo: String) : State

    private val state = MutableStateFlow<State?>(null)
    /** The page's download: running, or how the last one ended until the page has said so ([seen]) */
    val current: StateFlow<State?> = state.asStateFlow()

    @Volatile private var client: HttpClient? = null
    /** The client the Hub is asked through; tests can hand in their own. Made at the first ask */
    internal var http: HttpClient
        get() = client ?: synchronized(this) { client ?: HfHub.client().also { client = it } }
        set(value) { client = value }
    /** The Hub's address; tests point it elsewhere */
    internal var base: String = HfHub.BASE
    /** Where the models go; tests hand in a folder of their own */
    internal var folders: () -> ModelFolders = { ModelFolders.amp }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    @Volatile private var job: Job? = null
    private val busy = mutableSetOf<String>()

    /** `HF_TOKEN` from the environment, the one place a token comes from; never logged, printed or stored */
    fun token(): String? = System.getenv("HF_TOKEN")?.trim()?.takeIf { it.isNotEmpty() }

    fun hub(): HuggingFaceHub = HfHub(http, base, token())

    /** What [input] (a repo id or a huggingface.co address) names on the Hub, with its `config.json` read for its kind and labels; failures are [HfException]s */
    suspend fun lookUp(input: String): HfRepo {
        val hub = hub()
        val repo = hub.fetchRepo(HfRef.parse(input))
        return repo.copy(config = hub.fetchConfig(repo))
    }

    /** Models of the Hub matching [text] in [format] and of [kind]; [cursors] for the next page. Failures are [HfException]s */
    suspend fun search(text: String, format: HfSearchFormat, kind: HfSearchKind = HfSearchKind.ANY, cursors: Map<String, String>? = null, limit: Int = HfHub.SEARCH_LIMIT, size: HfSize? = null): HfSearchPage = hub().searchModels(text, format, kind, cursors, limit, size)

    /** Starts the page's download of [pick] as [name]; false while one runs */
    fun start(repo: HfRepo, pick: HfPick, name: String): Boolean {
        if (state.value is Running) return false
        if (!claim(name)) {
            state.value = Failed(name, repo.id, HfProblem.TAKEN, "$name is being downloaded already, by a script")
            return true
        }
        state.value = Running(name, repo.id)
        if (pick.format.opener == null) logInternal(foreignWarning(repo.id, pick, name), LogLevel.ERROR)
        job = scope.launch {
            try {
                val dir = hub().downloadModel(repo, pick, name, folders(), onProgress = { p -> if (state.value is Running) state.value = Running(name, repo.id, p) })
                QuantizedVersions.supersede(dir)
                val place = HfHub.ampPath(pick, dir.name)
                logInternal("importFromHuggingFace: ${repo.id} (${pick.describe()}) is in $place")
                state.value = Done(name, repo.id, pick.format, pick.size, place)
            } catch (e: CancellationException) {
                state.value = Cancelled(name, repo.id)
                throw e
            } catch (e: HfException) {
                logInternal("importFromHuggingFace: ${repo.id}: ${e.message}", LogLevel.ERROR)
                state.value = Failed(name, repo.id, e.problem, e.message ?: "The download stopped")
            } catch (e: Exception) {
                logInternal("importFromHuggingFace: ${repo.id}: ${e.message}", LogLevel.ERROR)
                state.value = Failed(name, repo.id, HfProblem.SERVER, "The download of ${repo.id} stopped: ${e.message ?: e.javaClass.simpleName}")
            } finally {
                release(name)
            }
        }
        return true
    }

    /** Stops the page's download and throws away what came of it */
    fun cancel() {
        val running = state.value as? Running ?: return
        val stopping = job ?: return
        scope.launch {
            stopping.cancelAndJoin()
            ImportedList.discard(folders(), running.name)
        }
    }

    /** The page has shown how the last download ended */
    fun seen() {
        if (state.value !is Running) state.value = null
    }

    /**
     * For a script: the local name of [input]'s model, downloaded first (its default pick, as the page would choose)
     * when `AMP/models/<type>/<name>` (a text model's `AMP/models/text/<name>`, a voice's `AMP/models/speech/<name>`) isn't there yet. [name] is the folder's name, blank for the repo's last part.
     * Blocking; [say] hears the start and the end, the console's internal level each quarter of a big download. A repo with
     * several files that run here is said first as a numbered menu with the default marked (a pair: its encoders and
     * decoders); [choose] then answers the pick (HfMenu.choose reads an answer), or null to decline, before the download.
     */
    fun ensure(input: String, name: String = "", say: (String) -> Unit = {}, choose: ((HfMenu) -> HfPick?)? = null): String {
        if (input.endsWith(".json", ignoreCase = true) && File(input).isFile) {
            throw HfException(HfProblem.BAD_INPUT, "$input is a file, not a model: importFromHuggingFace(File(\"$input\")) imports the models it lists")
        }
        val ref = HfRef.parse(input)
        val local = if (name.isBlank()) ref.defaultName else HfRef.localName(name)
        val folders = folders()
        // Looked for in AMP whatever its kind, as initModel looks names up
        val dir = folders.modelDir(local)
        if (dir != null && dir.parentFile == folders.intents) throw HfException(HfProblem.TAKEN, "AMP/models/intents/$local is an intent model: give this one another name, importFromHuggingFace(\"${ref.repo}\", \"other-name\")")
        if (dir != null && dir.isDirectory) {
            val had = ImportedList.read(dir) ?: return local
            val same = had.repo.equals(ref.repo, ignoreCase = true) || ('/' !in ref.repo && had.repo.substringAfterLast('/').equals(ref.repo, ignoreCase = true))
            if (same) return local
            throw HfException(HfProblem.TAKEN, "AMP/models/${dir.parentFile.name}/$local holds ${had.repo}, not ${ref.repo}: give this one another name, importFromHuggingFace(\"${ref.repo}\", \"other-name\")")
        }
        if (!claim(local)) throw HfException(HfProblem.TAKEN, "$local is being downloaded already, from the Models page; wait for it to end")
        try {
            return runBlocking {
                val hub = hub()
                val repo = hub.fetchRepo(ref)
                val listing = repo.listing
                val pick = listing.defaultPick(ref)?.let(listing::pick)
                    ?.let { pick -> listing.menu(ref, pick, repo.id, local)?.let { menu -> menuPick(pick, menu, say, choose) } ?: pick }
                    ?: throw if (ref.path != null && listing.candidates.isNotEmpty()) HfException(HfProblem.NOTHING_RUNNABLE, "${repo.id} has no model file under ${ref.path}: no such ${if (ref.file) "file" else "folder"}, or no model of a format the app knows in it; the address's path should name one")
                    else listing.nothingRunnable(repo.id)
                if (pick.format.opener == null) say(foreignWarning(repo.id, pick, local))
                say("importFromHuggingFace: downloading ${repo.id} (${pick.describe()}) into ${HfHub.ampPath(pick, local)}")
                var quarter = 0
                val dir = hub.downloadModel(repo, pick, local, folders, onProgress = { p ->
                    val now = (p.fraction * 4).toInt()
                    if (now > quarter && p.total > BIG) { quarter = now; logInternal("importFromHuggingFace: $local ${now * 25}% of ${bytes(p.total)}") }
                })
                QuantizedVersions.supersede(dir, say)
                say("importFromHuggingFace: ${repo.id} is in ${HfHub.ampPath(pick, local)}; " + if (pick.format.opener != null) "${pick.format.opener}(\"$local\") opens it" else "initModel(\"$local\") warns and refuses it until ${pick.format.label} is supported")
                local
            }
        } finally {
            release(local)
        }
    }

    /**
     * The models [list] describes ([HfModelList]), each as [ensure] brings it in; the names to open them by, in the file's order.
     * One that can't be had doesn't keep the rest from coming in: the [HfException] at the end names every one that is missing,
     * and a next call asks the network only for those.
     */
    fun ensureAll(list: File, say: (String) -> Unit = {}): List<String> {
        val models = HfModelList.read(list)
        val missing = mutableListOf<Pair<HfModelList.Entry, HfException>>()
        val names = models.mapNotNull { m ->
            try {
                ensure(m.repo, m.name, say)
            } catch (e: HfException) {
                missing += m to e
                null
            }
        }
        if (missing.isNotEmpty()) throw HfException(missing.first().second.problem,
            "${missing.size} of the ${models.size} models of ${list.path} not imported:" + missing.joinToString("") { (m, e) -> "\n  ${m.repo}: ${e.message}" })
        return names
    }

    /** [choose]'s pick over the menu; without a chooser the menu is said and the default [pick] taken; DECLINED on a null */
    private fun menuPick(pick: HfPick, menu: HfMenu, say: (String) -> Unit, choose: ((HfMenu) -> HfPick?)?): HfPick {
        if (choose == null) {
            say(menu.text())
            return pick
        }
        return choose(menu) ?: throw HfException(HfProblem.DECLINED, "${menu.repo} not imported")
    }

    /** What an import of a foreign format is told before it downloads: it comes in, but initModel does not run it yet */
    fun foreignWarning(repo: String, pick: HfPick, name: String): String =
        "importFromHuggingFace: warning: $repo comes in as ${pick.format.label} (${pick.candidate.main.path}), which initModel does not run yet; " +
            "it is imported as $name all the same, and initModel(\"$name\") warns and refuses it until there is a loader. ${HfListing.FOREIGN_ADVICE}"

    private fun claim(name: String) = synchronized(busy) { busy.add(name) }
    private fun release(name: String) = synchronized(busy) { busy.remove(name) }

    private const val BIG = 20L shl 20
}
