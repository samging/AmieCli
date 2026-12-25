package org.example.project.components.terminal.window.controller.huggingFace

import kotlinx.coroutines.runBlocking
import org.example.project.amp.ModelFolders
import java.io.File

/**
 * Where a model file came from and whether it is still that: the repo and commit its folder's `source.json` names, its bytes
 * against the ones the Hub lists there, whether the repo has others by now, and the model it was fine-tuned from, by the
 * `base_model:` tags of the Hub. The Hub is only read; without it what the import recorded is used, and [Origin.note] says so.
 */
object ModelOrigins {
    /**
     * [repo], [revision] and [path] are what the import took, null for a file that didn't come from the Hub. [matches] says
     * whether its bytes (and its external data's) are the ones of that commit, null when nothing can tell, and [problem] why they aren't.
     * [latest] says whether the repo's main branch has the same bytes, null when unknown. [fineTunedFrom] is the model it, or what it was converted
     * from, was fine-tuned from ([UNNAMED] when only a tag or its name says it was), null when the Hub states none; [lineage] each step as "repo (relation) base"; [note] what couldn't be told
     */
    data class Origin(
        val repo: String?, val revision: String?, val path: String?, val matches: Boolean?, val problem: String?, val latest: Boolean?,
        val fineTunedFrom: String?, val lineage: List<String>, val note: String?,
    )

    /** A base a model names, and how it was made from it: a word of [RELATIONS], or [UNSTATED] */
    internal data class Base(val relation: String, val repo: String)

    /** The origin of [file], by the nearest folder above it in [folders] that has a `source.json`. Trouble with the Hub is a note, never thrown; blocking */
    fun of(file: File, folders: ModelFolders = ModelFolders.amp, hub: HuggingFaceHub = HfImports.hub()): Origin {
        val model = file.absoluteFile.let { File(it.parentFile.canonicalFile, it.name) }
        val dir = sourceFolder(model, folders) ?: return nowhere("it did not come from the Hub: no source.json in AMP/models says where it is from")
        val source = ImportedList.read(dir) ?: return nowhere("its source.json can't be read, so where it came from is unknown")
        val path = model.relativeTo(dir).invariantSeparatorsPath
        val notes = ArrayList<String>()
        if (!model.isFile) return Origin(source.repo, source.revision, path, false, "$path is missing", null, null, emptyList(), null)

        val here = filesOf(model).associate { it.relativeTo(dir).invariantSeparatorsPath to HfVerify.digest(it) }
        val pinned = ask(hub, source.repo, source.revision).onFailure { notes += "commit ${source.revision.take(8)} of ${source.repo} can't be read (${it.message}), so its bytes were checked by its source.json" }.getOrNull()
        val listed = pinned?.files?.filter { belongs(it.path, path) }?.associateBy { it.path }
        val expected = when {
            listed == null -> recorded(source, path)
            // A voice's files are put elsewhere than the repo has them
            path !in listed && source.files.any { it.path == path } -> recorded(source, path).also { notes += "the Hub lists no $path at ${source.revision.take(8)}, so its bytes were checked by its source.json" }
            else -> listed
        }
        val (matches, problem) = compare(path, here, expected, if (expected === listed) "the Hub" else "source.json")
        if (matches == null) notes += "nothing recorded says what its bytes were, so they weren't checked"

        val main = ask(hub, source.repo, null).onFailure { notes += "the newest version of ${source.repo} can't be read (${it.message})" }.getOrNull()
        val latest = main?.let { m -> m.files.filter { belongs(it.path, path) }.associateBy { it.path } }?.takeIf { path in it }?.let { compare(path, here, it, "the Hub").first }
        if (main != null && latest == null) notes += "${source.repo} has no $path any more"

        val lineage = ArrayList<String>()
        val from = (main ?: pinned)?.let { fineTunedFrom(it, hub, lineage, notes) }
        return Origin(source.repo, source.revision, path, matches, problem, latest, from, lineage, notes.joinToString("; ").ifEmpty { null })
    }

    private fun nowhere(why: String) = Origin(null, null, null, null, null, null, null, emptyList(), why)

    private fun sourceFolder(model: File, folders: ModelFolders): File? {
        val root = folders.root.canonicalFile
        if (!model.startsWith(root)) return null
        return generateSequence(model.parentFile) { it.parentFile }.takeWhile { it != root }.firstOrNull { File(it, ImportedList.SOURCE).isFile }
    }

    /** Whether [other] is the model at [path] or its external data: `model.onnx.data`, `model.onnx_data`, `model.onnx_data_1` */
    private fun belongs(other: String, path: String) = other == path || DATA.matches(other.removePrefix(path).takeIf { other.startsWith(path) }.orEmpty())

    private fun filesOf(model: File): List<File> = listOf(model) + model.parentFile.listFiles { f -> f.isFile && f != model && belongs(f.name, model.name) }.orEmpty().sortedBy { it.name }

    private fun recorded(source: ImportedSource, path: String) = source.files.filter { belongs(it.path, path) }.associate { it.path to HfFile(it.path, it.size, it.sha256) }

    /** Whether the files [here] are the [expected] ones, and why not. Null when a size is all there is to tell by, or the model at [path] isn't listed by a source that may lack it */
    private fun compare(path: String, here: Map<String, HfDigest>, expected: Map<String, HfFile>, who: String): Pair<Boolean?, String?> {
        val problems = (here.keys + expected.keys).mapNotNull { name ->
            val digest = here[name] ?: return@mapNotNull "$name is missing"
            val file = expected[name] ?: return@mapNotNull "$name is not among the files $who lists"
            HfVerify.mismatch(file, digest)?.let { "$name has changed: ${it.replace("the Hub lists", "$who lists")}" }
        }
        return when {
            problems.isNotEmpty() -> false to problems.joinToString("; ")
            path !in expected || expected.values.any { it.sha256 == null && it.oid == null } -> null to null
            else -> true to null
        }
    }

    private fun ask(hub: HuggingFaceHub, repo: String, revision: String?): Result<HfRepo> = runCatching { runBlocking { hub.fetchRepo(HfRef(repo, revision)) } }

    /** The bases the `base_model:` tags name. The Hub gives each twice, with its relation and without: a base of no relation at all is [UNSTATED] */
    internal fun basesOf(tags: List<String>): List<Base> {
        val named = tags.filter { it.startsWith(TAG) }.map { it.removePrefix(TAG) }
        val related = named.filter { it.substringBefore(':', "") in RELATIONS }.map { Base(it.substringBefore(':'), it.substringAfter(':')) }
        return (related + named.filter { ':' !in it && related.none { r -> r.repo.equals(it, ignoreCase = true) } }.map { Base(UNSTATED, it) }).distinct()
    }

    /** The model [start] was fine-tuned from, itself or through what it was converted from, up to [MOST_HOPS] steps back; each step goes into [lineage] */
    private fun fineTunedFrom(start: HfRepo, hub: HuggingFaceHub, lineage: MutableList<String>, notes: MutableList<String>): String? {
        var repo = start
        val seen = mutableSetOf(start.id.lowercase())
        repeat(MOST_HOPS) { hop ->
            val bases = basesOf(repo.tags)
            // Many say it only by a plain tag or in their name (…-finetuned-sst-2-english), with no base to follow
            if (bases.none { it.relation in TRAINED }) saidOf(repo)?.let { said ->
                bases.forEach { lineage += "${repo.id} (${it.relation}) ${it.repo}" }
                lineage += "${repo.id} ($said)"
                return UNNAMED
            }
            if (bases.isEmpty()) {
                notes += "the Hub states no base model for ${repo.id}"
                return null
            }
            bases.forEach { lineage += "${repo.id} (${it.relation}) ${it.repo}" }
            bases.filter { it.relation in TRAINED }.takeIf { it.isNotEmpty() }?.let { trained -> return trained.joinToString(", ") { it.repo } }
            val next = bases.first().repo
            if (!seen.add(next.lowercase())) {
                notes += "the base models the Hub states go round in a circle at $next"
                return null
            }
            if (hop == MOST_HOPS - 1) {
                notes += "its base models were followed $MOST_HOPS steps back, to $next"
                return null
            }
            repo = ask(hub, next, null).getOrElse {
                notes += "its base $next can't be read (${it.message}), so whether that was fine-tuned is unknown"
                return null
            }
        }
        return null
    }

    /** How [repo] says it was fine-tuned without naming a base: by a tag or its name; null when it doesn't */
    private fun saidOf(repo: HfRepo): String? =
        repo.tags.firstOrNull { it.lowercase() in TUNED_TAGS }?.let { "tagged $it" } ?: "fine-tuned by its name".takeIf { TUNED_NAME.containsMatchIn(repo.id.substringAfter('/')) }

    /** What [Origin.fineTunedFrom] says when a model is a fine-tune and its base isn't named */
    const val UNNAMED = "a model the Hub doesn't name"
    private val TUNED_TAGS = setOf("finetuned", "fine-tuned", "finetune", "fine-tune", "generated_from_trainer")
    private val TUNED_NAME = Regex("fine-?_?tuned?", RegexOption.IGNORE_CASE)
    private const val TAG = "base_model:"
    private const val UNSTATED = "relation unstated"
    private const val MOST_HOPS = 3

    /** Relations that leave other weights than the base's; `quantized` is the same model written another way */
    private val TRAINED = setOf("finetune", "adapter", "merge")
    private val RELATIONS = TRAINED + "quantized"
    private val DATA = Regex("""[._]data(_\d+)?""")
}
