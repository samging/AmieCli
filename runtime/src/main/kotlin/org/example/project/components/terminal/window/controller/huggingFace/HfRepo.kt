package org.example.project.components.terminal.window.controller.huggingFace

import org.example.project.components.terminal.window.controller.modelLoaders.imported.QuantizedVersions
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.longOrNull
import org.example.project.components.terminal.window.controller.util.bytes

/** What went wrong bringing a model in, so the page and a script can say it and a test can tell the cases apart */
enum class HfProblem {
    BAD_INPUT, NOT_FOUND, OFFLINE, GATED, NOTHING_RUNNABLE, DISK, INCOMPLETE, SERVER, TAKEN, DECLINED,
    /** A file came in whole but its bytes are not the ones the Hub lists (its SHA-256 or git id differ), twice */
    CORRUPT,
}

/** A failure with its [problem] and a message in the app's words, ready for a notice or a console line; it never holds the token */
class HfException(val problem: HfProblem, message: String, cause: Throwable? = null) : Exception(message, cause)

/**
 * A file of a repo, by its path in the repo; [size] is null when the Hub did not say. [sha256] is an LFS file's (the
 * weights), [oid] the git blob id every file has; null when the Hub's tree did not list them. A download is checked by them
 */
data class HfFile(val path: String, val size: Long?, val sha256: String? = null, val oid: String? = null) {
    val name: String get() = path.substringAfterLast('/')
    val dir: String get() = path.substringBeforeLast('/', "")
}

/**
 * What a repo's `config.json` says of the model: its kind ([modelType], such as bert or vits), its [architectures]
 * and the [labels] it answers with (`id2label`, in the order of their ids), so a classifier's labels show before it
 * is downloaded and are kept with it after.
 */
data class HfConfig(val modelType: String? = null, val architectures: List<String> = emptyList(), val labels: List<String> = emptyList()) {
    /** "greeting, lights, weather", or the first [most] and how many more */
    fun describeLabels(most: Int = 12): String? = labels.takeIf { it.isNotEmpty() }?.let { l ->
        l.take(most).joinToString() + if (l.size > most) " and ${l.size - most} more" else ""
    }
}

/**
 * A repo at one commit, as the Hub describes it: its id (the Hub's own spelling), the commit, every file, its [task]
 * (the Hub's pipeline tag, null when it has none), its `config.json` once read ([config], by [HfHub.config]) and what was asked
 */
data class HfRepo(
    val id: String,
    val sha: String,
    val files: List<HfFile>,
    /** The Hub asks for its terms to be accepted before the files can be read */
    val gated: Boolean = false,
    val private: Boolean = false,
    val asked: HfModelAddress = HfRef(id),
    val task: String? = null,
    val config: HfConfig? = null,
    /** The Hub's tags; those of `base_model:` say what it was made from, see [ModelOrigins] */
    val tags: List<String> = emptyList(),
) {
    val listing: HfListing get() = HfListing.fromRepoFiles(files)
}

/**
 * One model of a repo that runs here: its [main] file, the files it can't run without ([parts]: an ONNX file's external
 * data, a SavedModel's `variables/` and `assets/`) and, for an ONNX file, the variant its name says (quantized, int8, fp16…).
 */
data class HfCandidate(val format: HfFormat, val main: HfFile, val parts: List<HfFile> = emptyList(), val variant: String? = null) {
    val files: List<HfFile> get() = listOf(main) + parts
    val size: Long get() = files.sumOf { it.size ?: 0 }
}

/** Files that hold weights but no model that runs by itself: shards of one file count as one row, [label] names them */
data class HfWeights(val label: String, val files: List<HfFile>, val reason: String) {
    val size: Long get() = files.sumOf { it.size ?: 0 }
}

/**
 * What will be downloaded: the chosen model and the config and tokenizer files that go with it. A [text] pick is an
 * ONNX Runtime GenAI export (a `genai_config.json` beside its main file): it lands in AMP/models/text, files flat
 */
/**
 * What to download: the model's files and the companions that go with it. [text] is an ONNX Runtime GenAI chat model,
 * which lands flat in `AMP/models/text`; [speech] a Piper voice (an ONNX with its `.onnx.json` beside it, or a
 * `tokens.txt` or `espeak-ng-data/`), which lands flat in `AMP/models/speech`, made ready for the speech package
 */
data class HfPick(val candidate: HfCandidate, val companions: List<HfFile>, val text: Boolean = false, val speech: Boolean = false, val also: List<HfCandidate> = emptyList()) {
    /** The model's files, the other models that go with it (a pair's decoders) and the companions */
    val files: List<HfFile> get() = (candidate.files + also.flatMap { it.files } + companions).distinctBy { it.path }
    val size: Long get() = files.sumOf { it.size ?: 0 }
    val format: HfFormat get() = candidate.format

    /** "onnx/model.onnx and 4 more, 90.4 MB"; a pair: "onnx/encoder_model.onnx with onnx/decoder_model.onnx and 4 more, 223.8 MB" */
    fun describe(): String = candidate.main.path + (if (also.isEmpty()) "" else " with " + also.joinToString { it.main.path }) +
        (if (files.size > 1 + also.size) " and ${files.size - 1 - also.size} more" else "") + ", " + bytes(size)
}

/**
 * An encoder and decoder pair in one folder, as optimum exports a sequence-to-sequence model: `encoder_model.onnx`
 * with `decoder_model.onnx` and, when there, `decoder_with_past_model.onnx` or `decoder_model_merged.onnx`. One of
 * them alone runs nothing a text can fill, so an import takes the pair whole and initMod opens both sessions.
 */
data class HfPair(val encoders: List<HfCandidate>, val decoders: List<HfCandidate>, val taken: List<HfCandidate>) {
    /** Every file of the pair, the encoders first */
    val all: List<HfCandidate> get() = encoders + decoders
}

/**
 * The choice an import offers when a repo has more than one file that runs here: every candidate numbered, as `hf info`
 * lists them, with what the import takes by default marked. A pair's menu is its encoders and decoders, several taken;
 * any other takes one. [choose] reads an answer into the pick.
 */
class HfMenu(private val listing: HfListing, val items: List<HfCandidate>, val taken: List<HfCandidate>, val pair: HfPair?, val repo: String, val local: String, val companions: List<HfFile>) {
    /** The numbers of [taken], "1 3 7" */
    val takenNumbers: String get() = taken.joinToString(" ") { "${items.indexOf(it) + 1}" }

    /** The menu's first line: what the repo is and what the import takes */
    fun title(): String = if (pair != null) "$repo is an encoder and decoder pair; the import takes the files marked:"
        else "$repo has ${items.size} files that run here; the import takes the one marked:"

    /** A row's text: the format (not in a pair, where every file is ONNX), the path and the size */
    fun label(c: HfCandidate): String = "${if (pair == null) c.format.shown + ": " else ""}${c.main.path} (${bytes(c.size)})"

    /** The lines beneath the rows: the companions and, for a pair, what initMod gives */
    fun footer(): List<String> = listOf("  with: " + companions.joinToString { it.path }.ifEmpty { "nothing else" }) +
        listOfNotNull(if (pair != null) "  initMod(\"$local\") opens both sessions: .encoder and .decoder take tensors (.inputs names them), .tokens(text) gives the ids and .text(ids) the words, .startToken and .endToken bound the decoding; a script wires the two" else null)

    /** The whole menu as text, for a pipe or a script's log: the files numbered with the default marked */
    fun text(): String {
        fun rows(models: List<HfCandidate>) = models.joinToString("\n") { c -> "    ${(items.indexOf(c) + 1).toString().padStart(2)}  ${label(c)}" + if (c in taken) "  <- taken" else "" }
        val body = if (pair != null) "  encoders\n" + rows(pair.encoders) + "\n  decoders\n" + rows(pair.decoders) else rows(items)
        return title() + "\n" + body + "\n" + footer().joinToString("\n")
    }

    /**
     * The pick [answer] names: the numbers of [items] from 1, file names or paths, apart by spaces or commas; blank is
     * [taken]. Refused (IllegalArgumentException) when a word names nothing, when a pair's answer has no encoder or no
     * decoder, or when any other has more than one file.
     */
    fun choose(answer: String): HfPick {
        val words = answer.split(' ', ',', ';').map { it.trim() }.filter { it.isNotEmpty() }
        val chosen = if (words.isEmpty()) taken else words.map { word ->
            word.toIntOrNull()?.let { items.getOrNull(it - 1) ?: throw IllegalArgumentException("$word: the files go from 1 to ${items.size}") }
                ?: items.firstOrNull { it.main.path.equals(word, ignoreCase = true) || it.main.name.equals(word, ignoreCase = true) }
                ?: throw IllegalArgumentException("'$word' names no file of the list; a number from 1 to ${items.size} or a file's name does")
        }.distinct()
        if (pair != null) {
            if (chosen.none { it in pair.encoders }) throw IllegalArgumentException("an encoder is needed too (${pair.encoders.joinToString { "${items.indexOf(it) + 1}" }})")
            if (chosen.none { it in pair.decoders }) throw IllegalArgumentException("a decoder is needed too (${pair.decoders.joinToString { "${items.indexOf(it) + 1}" }})")
            return listing.pick(pair, items.filter { it in chosen })
        }
        if (chosen.size != 1) throw IllegalArgumentException("one file: the import takes one model, the numbers name ${chosen.size}")
        return listing.pick(chosen.single())
    }
}

/**
 * The files of a repo sorted for the page: what runs here, by format, the weights that don't, and the config and
 * tokenizer files a model takes along. Only what to show and choose is decided here; opening a model is initMod's part.
 */
data class HfListing(val candidates: List<HfCandidate>, val weights: List<HfWeights>, val companions: List<HfFile>) {
    val byFormat: Map<HfFormat, List<HfCandidate>> get() = HfFormat.allFormats.associateWith { f -> candidates.filter { it.format == f } }.filterValues { it.isNotEmpty() }

    /**
     * The companions in [candidate]'s folder or a folder above it: `config.json` at the root goes with `onnx/model.onnx`,
     * and so does a `voices/` folder there (a speech model's voices), whole
     */
    fun companionsOf(candidate: HfCandidate): List<HfFile> {
        val dirs = generateSequence(candidate.main.dir) { d -> if (d.isEmpty()) null else d.substringBeforeLast('/', "") }.toSet()
        return companions.filter { home(it) in dirs }
    }

    /** The pair [candidate] belongs to: the ONNX files of its folder and variant named encoder_model and decoder_*; null when it is no pair */
    fun pairOf(candidate: HfCandidate): HfPair? {
        if (candidate.format != HfFormat.ONNX) return null
        val folder = candidates.filter { it.format == HfFormat.ONNX && it.main.dir == candidate.main.dir }
        val encoders = folder.filter { it.main.name.lowercase().startsWith("encoder_model") }.sortedBy { it.main.path.lowercase() }
        val decoders = folder.filter { it.main.name.lowercase().startsWith("decoder_") }.sortedBy { it.main.path.lowercase() }
        if (encoders.isEmpty() || decoders.isEmpty() || candidate !in encoders + decoders) return null
        // Taken by default: the candidate's variant (the full one, as a rule), and of its decoders every one but
        // decoder_model_merged, which is the plain decoder and the with-past one in one file, when both are there
        val sameEncoders = encoders.filter { it.variant == candidate.variant }.ifEmpty { encoders.take(1) }
        val sameDecoders = decoders.filter { it.variant == candidate.variant }.ifEmpty { decoders }
        val merged = sameDecoders.filter { it.main.name.lowercase().contains("merged") }
        val takenDecoders = if (merged.size < sameDecoders.size - 1) sameDecoders - merged.toSet() else sameDecoders
        return HfPair(encoders, decoders, sameEncoders + takenDecoders)
    }

    /**
     * The menu an import of [ref] offers over its default [pick]: a pair's encoders and decoders, else every candidate
     * when there are several; null when there is nothing to choose, or the address named a file or folder itself
     */
    fun menu(ref: HfModelAddress?, pick: HfPick, repo: String, local: String): HfMenu? {
        pairOf(pick.candidate)?.let { pair -> return HfMenu(this, pair.all, pair.taken, pair, repo, local, pick.companions) }
        if (ref?.path != null || candidates.size < 2) return null
        return HfMenu(this, candidates, listOf(pick.candidate), null, repo, local, pick.companions)
    }

    /** The pick of [taken] out of [pair]: the first encoder its main file, the rest alongside */
    fun pick(pair: HfPair, taken: List<HfCandidate>): HfPick {
        val main = taken.first { it in pair.encoders }
        return HfPick(main, companionsOf(main), also = taken.filter { it != main })
    }

    fun pick(candidate: HfCandidate): HfPick {
        val dir = candidate.main.dir
        // A pair comes whole, the encoder as its main file
        pairOf(candidate)?.let { pair -> return pick(pair, pair.taken) }
        val text = candidate.format == HfFormat.ONNX && companions.any { it.dir == dir && it.name == GENAI_CONFIG }
        if (text) return HfPick(candidate, companions.filter { it.dir == dir && it.name in TEXT_COMPANIONS }, text = true)
        val own = companionsOf(candidate)
        val speech = candidate.format == HfFormat.ONNX && (candidate.parts.any { it.path == "${candidate.main.path}.json" } ||
            own.any { (it.dir == dir && it.name == "tokens.txt") || it.path.split('/').contains("espeak-ng-data") })
        // A voice takes what sits beside it and the phoneme data, not a repo's index of every voice above it
        return if (speech) HfPick(candidate, own.filter { it.dir == dir || it.path.split('/').any { part -> part in COMPANION_DIRS } }, speech = true)
        else HfPick(candidate, own)
    }

    /**
     * The model to download when nobody chose: the file an address named, else one in the folder it named (null when
     * nothing runs there), else ONNX
     * first, a quantized version before the full model and that before another data type (an 8-bit one first, then a
     * 4-bit one, [QuantizedVersions.rank]), then the other formats; the shallowest and shortest path breaks a tie.
     */
    fun defaultPick(ref: HfModelAddress? = null): HfCandidate? {
        val path = ref?.path?.trimEnd('/')
        val pool = when {
            path == null -> candidates
            ref.file -> candidates.filter { c -> c.files.any { it.path == path } }
            else -> candidates.filter { it.main.path.startsWith("$path/") }
        }
        // An address that names a file or a folder means that one: with nothing runnable there, nothing is picked in its place
        if (pool.isEmpty()) return null
        return pool.minWithOrNull(
            compareBy<HfCandidate> { it.format.importRank }
                .thenBy { QuantizedVersions.rank(it.variant) }
                .thenBy { if (it.main.name == "model.onnx" || it.main.name == "saved_model.pb" || it.main.name.startsWith("model_")) 0 else 1 }
                .thenBy { it.main.path.count { c -> c == '/' } }
                .thenBy { it.main.path.length }
                .thenBy { it.main.path }
        )
    }

    /** What a repo with no model file at all is told (a foreign format is a candidate, so it never comes to this), naming what it has instead */
    fun nothingRunnable(repo: String): HfException = HfException(
        HfProblem.NOTHING_RUNNABLE,
        "$repo has no model file: no ONNX, TorchScript, TensorFlow SavedModel or TFLite file, nor Safetensors, PyTorch weights, GGUF or Keras H5" +
            (weights.firstOrNull()?.let { w -> ", only weights (${w.label}${if (weights.size > 1) " and ${weights.size - 1} more" else ""})" } ?: "") +
            ". An ONNX export of a model often has a repo of its own, such as onnx-community's or Xenova's",
    )

    companion object {
        /**
         * The files that go along with a model when they sit in its folder or above it: the config with the labels,
         * the tokenizer's files, and what a speech or an image model needs besides (its generation config, the tokens,
         * lexicon and voices of a text-to-speech export, a label list)
         */
        val COMPANIONS = setOf(
            "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
            "vocab.txt", "vocab.json", "merges.txt", "spiece.model", "sentencepiece.bpe.model", "tokenizer.model", "spm_char.model", "preprocessor_config.json",
            "generation_config.json", GENAI_CONFIG, "normalizer.json", "tokens.txt", "lexicon.txt", "voices.json", "labels.txt", "labels.json", "classes.txt", "modules.json",
        )
        /** What an ONNX Runtime GenAI export keeps beside its decoder, and what of its folder a text pick takes */
        const val GENAI_CONFIG = "genai_config.json"
        val TEXT_COMPANIONS = setOf(GENAI_CONFIG, "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
        /** Folders that go along whole: a text-to-speech model's voices, the phoneme data a Piper or VITS export reads, how an embedding model pools its words */
        val COMPANION_DIRS = setOf("voices", "espeak-ng-data", "1_Pooling")

        /** The folder a companion belongs to: its own, or for a file of a companion folder the one that folder is in */
        fun home(f: HfFile): String {
            val parts = f.dir.split('/').filter { it.isNotEmpty() }
            val at = parts.indexOfFirst { it in COMPANION_DIRS }
            return if (at < 0) f.dir else parts.take(at).joinToString("/")
        }
        /** What runs instead of a foreign format, today */
        const val FOREIGN_ADVICE = "An ONNX export of a model often has a repo of its own, such as onnx-community's or Xenova's"
        /** The ONNX variants in the order a default prefers them: the quantized ones (8-bit first), then none, then the rest */
        val VARIANTS: List<String?> = QuantizedVersions.QUANTIZED + listOf(null) + QuantizedVersions.OTHER_DTYPES
        /** The shards of one file: `model-00001-of-00004.safetensors` is `model`, `00004` and `.safetensors` */
        val SHARD = Regex("^(.*)-\\d{5}-of-(\\d{5})(\\.[^/]+)$")
        private val trainerState = Regex("^(optimizer|scheduler|scaler|rng_state[^/]*)\\.(pt|pth)$")

        /**
         * The files of a repo sorted for the page: each format claims its own and makes its models of them
         * ([HfFormat.claims], [HfFormat.candidatesFrom]), the trainer's state is set aside as weights, and the config and
         * tokenizer files are the companions
         */
        fun fromRepoFiles(files: List<HfFile>): HfListing {
            val stray = mutableListOf<Pair<HfFile, String>>()
            val claimed = LinkedHashMap<HfFormat, MutableList<HfFile>>()
            for (f in files) {
                if (trainerState.matches(f.name.lowercase())) { stray += f to "The trainer's state for going on with training, not a model"; continue }
                val format = HfFormat.allFormats.firstOrNull { it.claims(f) } ?: continue
                claimed.getOrPut(format) { mutableListOf() } += f
            }
            val candidates = claimed.flatMap { (format, own) -> format.candidatesFrom(own, files) }
            // Shards of one file are one row: model-00001-of-00004.safetensors to model-00004-of-00004.safetensors
            val weights = stray.groupBy { (f, reason) -> (SHARD.find(f.path)?.let { m -> "${m.groupValues[1]}-*-of-${m.groupValues[2]}${m.groupValues[3]}" } ?: f.path) to reason }
                .map { (key, list) -> HfWeights(key.first, list.map { it.first }, key.second) }
                .sortedBy { it.label }
            val companions = files.filter { it.name in COMPANIONS || it.dir.split('/').any { d -> d in COMPANION_DIRS } }
            return HfListing(candidates.sortedBy { it.main.path }, weights, companions)
        }
    }
}

/** The Hub API's answers, read: `/api/models/{repo}` (the commit, the files, gated or not) and `/tree/{rev}?recursive=true` (sizes) */
object HfJson {
    private val json = Json { ignoreUnknownKeys = true }

    /** What `/api/models/{repo}` (or `/revision/{rev}`) says: the repo's own id, its commit, its file paths, gated, private, its task and its tags */
    data class Info(val id: String, val sha: String, val siblings: List<String>, val gated: Boolean, val private: Boolean, val task: String? = null, val tags: List<String> = emptyList())

    fun info(text: String): Info {
        val root = parse(text) as? JsonObject ?: throw unreadable("a model")
        val id = root.string("id") ?: root.string("modelId") ?: throw unreadable("a model")
        val sha = root.string("sha") ?: throw unreadable("a model's commit")
        val siblings = (root["siblings"] as? JsonArray).orEmpty().mapNotNull { (it as? JsonObject)?.string("rfilename") }
        // false, or the kind of gate: "auto" or "manual"
        val gated = when (val g = root["gated"]) {
            is JsonPrimitive -> g.booleanOrNull ?: (g.contentOrNull?.let { it.isNotBlank() && it != "false" } ?: false)
            else -> false
        }
        val private = (root["private"] as? JsonPrimitive)?.booleanOrNull ?: false
        val tags = (root["tags"] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
        return Info(id, sha, siblings, gated, private, root.string("pipeline_tag"), tags)
    }

    /**
     * A `config.json` read: the model type, the architectures and the labels of `id2label` in the order of their ids.
     * Anything that is not such a file is an empty config, never a failure: a model without labels is a model still
     */
    fun config(text: String): HfConfig {
        val root = parse(text) as? JsonObject ?: return HfConfig()
        val labels = (root["id2label"] as? JsonObject)?.entries
            ?.mapNotNull { (k, v) -> k.toIntOrNull()?.let { id -> id to ((v as? JsonPrimitive)?.contentOrNull ?: return@mapNotNull null) } }
            ?.sortedBy { it.first }?.map { it.second }.orEmpty()
        val architectures = (root["architectures"] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull }
        return HfConfig(root.string("model_type"), architectures, labels)
    }

    /** The files of one page of `/tree/{rev}?recursive=true`, with sizes (an LFS file's real size, not its pointer's) and hashes */
    fun tree(text: String): List<HfFile> {
        val entries = parse(text) as? JsonArray ?: throw unreadable("a list of files")
        return entries.mapNotNull { e ->
            val o = e as? JsonObject ?: return@mapNotNull null
            if (o.string("type") != "file") return@mapNotNull null
            val path = o.string("path") ?: return@mapNotNull null
            val lfs = o["lfs"] as? JsonObject
            val lfsSize = lfs?.let { (it["size"] as? JsonPrimitive)?.longOrNull }
            HfFile(path, lfsSize ?: (o["size"] as? JsonPrimitive)?.longOrNull, sha256 = lfs?.string("oid"), oid = o.string("oid"))
        }
    }

    /** The repo's files: the info's list with the tree's sizes and hashes, and what the tree has that the list hasn't */
    fun files(info: Info, tree: List<HfFile>): List<HfFile> {
        val listed = tree.associateBy { it.path }
        return (info.siblings.map { listed[it] ?: HfFile(it, null) } + tree.filter { it.path !in info.siblings }).distinctBy { it.path }
    }

    /** The next page of a paged answer, from its `Link: <…>; rel="next"` header */
    fun nextLink(header: String?): String? = header?.split(',')?.firstOrNull { it.contains("rel=\"next\"") }
        ?.substringAfter('<', "")?.substringBefore('>', "")?.takeIf { it.isNotBlank() }

    private fun parse(text: String): JsonElement? = runCatching { json.parseToJsonElement(text) }.getOrNull()

    private fun JsonObject.string(key: String): String? = (this[key] as? JsonPrimitive)?.takeIf { it.isString }?.contentOrNull

    private fun unreadable(what: String) = HfException(HfProblem.SERVER, "Hugging Face did not answer with $what; try again in a while")
}
