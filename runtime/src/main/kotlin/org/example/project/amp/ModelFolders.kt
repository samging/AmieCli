package org.example.project.amp

import org.example.project.getDirectory
import java.io.File

/**
 * Where the models are in an AMP folder: everything under `AMP/models/`, one folder per kind. This is the one owner of
 * these paths; `modulesDir`, `TextModels.dir`, `BundledModels`, `SpeechModels`, the Models page and the exporter all
 * read them here, and no other code builds them.
 *
 * | Folder | Holds |
 * |---|---|
 * | `models/bert/`, `models/bert/bge/` | the NER model and the encoder every intent model is trained on |
 * | `models/intents/<name>/` | the trained intent models (modules), with `intents/modules.json` as their registry |
 * | `models/text/<name>/` | the text models (Llama, Qwen) |
 * | `models/speech/<name>/` | Whisper and the voices speech.jar runs |
 * | `models/<type>/<name>/` | the other models, by type ([ModelType]): `onnx`, `pt`, `pt2`, `ptdPte`, `mlpackage`, `aoti`, ... both those brought in (a Hugging Face repo, a folder copied in) and those AmieConversion made from them, which are never converted again while their source is unchanged |
 * | `models/imported/` | where a download comes in (`.incoming`), and where models were before they were sorted by type ([ModelsMigration] sorts them) |
 * | `models/changes.log` | every move and conversion of a model, and why |
 *
 * Before November 2026 the three moving kinds lived in `AMP/modules/`, `AMP/textModels/` and
 * `AMP/pluginDir/config/speech/models/`. [ModelsMigration] renames them into place when the app starts; until it has
 * (a read-only folder, a bundle made before the move), a kind whose new folder is not there is read from its old one.
 * That fallback is kept for one release: in the release after 2026-11, drop the old branch of [folderFor] and [Kind.old].
 */
class ModelFolders(val amp: File) {
    /** A kind of model that moved: its folder under `models/` and the one it was in before */
    enum class Kind(val label: String, val new: String, val old: String) {
        INTENTS("intent models", "models/intents", "modules"),
        TEXT("text models", "models/text", "textModels"),
        SPEECH("speech models", "models/speech", "pluginDir/config/speech/models"),
    }

    /**
     * A type of model, as its folder `AMP/models/<folder>` holds it, in the order the folders are looked in: what runs as
     * it is first (ONNX on ONNX Runtime), then what is converted, then the formats no engine runs yet. [words] are the
     * format words of the app (ModelFormat.word, HfFormat.key) that land in it
     */
    enum class ModelType(val folder: String, val label: String, val words: Set<String>) {
        ONNX("onnx", "ONNX", setOf("onnx")),
        PT("pt", "TorchScript (.pt)", setOf("torchscript", "pt")),
        PT2("pt2", "ExportedProgram (.pt2)", setOf("pt2", "program")),
        PTD_PTE("ptdPte", "ExecuTorch (.pte + .ptd)", setOf("pte", "executorch")),
        MLPACKAGE("mlpackage", "CoreML (.mlpackage)", setOf("coreml", "mlpackage")),
        AOTI("aoti", "AOTInductor (.pt2)", setOf("aoti")),
        TENSORFLOW("tensorflow", "TensorFlow SavedModel", setOf("tensorflow")),
        TFLITE("tflite", "TFLite", setOf("tflite")),
        SAFETENSORS("safetensors", "Safetensors", setOf("safetensors")),
        PT_WEIGHTS("ptWeights", "PyTorch weights", setOf("pytorch-weights")),
        GGUF("gguf", "GGUF", setOf("gguf")),
        KERAS("keras", "Keras H5", setOf("keras")),

        /** Programs for a Mac's GPU, beside those of [PTD_PTE]. Last: whatever else a model is in goes before it */
        MLX("mlx", "ExecuTorch for MLX (.pte)", setOf("mlx"));

        companion object {
            /** The type of a format word (`onnx`, `torchscript`, `coreml`, `pytorch-weights`, ...); null for one of none */
            fun ofWord(word: String?): ModelType? = word?.trim()?.lowercase()?.let { w -> entries.firstOrNull { t -> w in t.words || t.folder.equals(w, true) } }
        }
    }

    /** `AMP/models` */
    val root: File get() = File(amp, "models")

    /** `AMP/models/<type>`, whether or not it is there yet */
    fun typeDir(type: ModelType): File = File(root, type.folder)

    /** `AMP/models/<type>/<name>`, whether or not it is there yet; null for a name that is no plain folder name */
    fun typeDir(type: ModelType, name: String): File? = plain(name)?.let { File(typeDir(type), it) }

    /** Every type's folder, in [ModelType]'s order */
    val typed: List<File> get() = ModelType.entries.map(::typeDir)

    /**
     * The folder of the model [name] among the types, the first in [ModelType]'s order (its ONNX before what was
     * converted from it), else in `imported/` where it was before it was sorted; null when there is none
     */
    fun typedDir(name: String): File? {
        val n = plain(name) ?: return null
        return (typed + imported).map { File(it, n) }.firstOrNull { it.isDirectory }
    }

    /** Every folder [name] has among the types, with its type, in [ModelType]'s order */
    fun typesOf(name: String): List<Pair<ModelType, File>> {
        val n = plain(name) ?: return emptyList()
        return ModelType.entries.map { it to File(typeDir(it), n) }.filter { it.second.isDirectory }
    }

    /** `AMP/models/changes.log`: every move and conversion of a model, one line each, and why */
    val changesLog: File get() = File(root, "changes.log")

    /** Adds [line] to [changesLog], with the time; a log that can't be written loses the line, never the work */
    fun logChange(line: String) {
        runCatching {
            root.mkdirs()
            changesLog.appendText("${java.time.Instant.now().truncatedTo(java.time.temporal.ChronoUnit.SECONDS)}  $line\n")
        }
    }

    private fun plain(name: String): String? = name.trim().takeUnless { it.isEmpty() || it == "." || it == ".." || '/' in it || '\\' in it }

    /** `AMP/models/bert`: the NER model, with the bge encoder in its `bge/` subfolder (unchanged by the move) */
    val bert: File get() = File(root, "bert")

    /** The trained intent models and their registry */
    val intents: File get() = folderFor(Kind.INTENTS)

    /** The text models */
    val text: File get() = folderFor(Kind.TEXT)

    /** The speech models, where speech.jar reads them unless its `models=` setting says otherwise */
    val speech: File get() = folderFor(Kind.SPEECH)

    /** Where a download comes in (`.incoming`), and where the models brought in were before they were sorted by type */
    val imported: File get() = File(root, "imported")

    /** The folder of [kind] under `models/`, whether or not it is there yet */
    fun newOf(kind: Kind): File = File(amp, kind.new)

    /** The folder [kind] was in before the move, whether or not it is still there */
    fun oldOf(kind: Kind): File = File(amp, kind.old)

    /**
     * The folder to read and write for [kind]: the new one, or the old one while only the old one is there. Neither
     * there: the new one, so a fresh folder starts in the new layout. The old branch is the one-release fallback.
     */
    fun folderFor(kind: Kind): File {
        val new = newOf(kind)
        return if (new.isDirectory || !oldOf(kind).isDirectory) new else oldOf(kind)
    }

    /**
     * The folder of the model [name] in this AMP, whatever its kind: `models/<type>` ([typedDir]), `models/text`,
     * `models/speech` or `models/intents`, looked for in that order. Null when there is none, or [name] is no plain folder name (a
     * path, `..`). An intent model is found by its folder's name; one the registry keeps under another folder is not
     */
    fun modelDir(name: String): File? {
        val n = plain(name) ?: return null
        return folderList.map { File(it, n) }.firstOrNull { it.exists() }
    }

    /** The folder of each kind of model, in the order [modelDir] looks a name up: the types, imported, text, speech, intents */
    val folderList: List<File> get() = typed + listOf(imported, text, speech, intents)

    /** Whether this AMP holds a model named [name], of any kind: what an import checks before it takes the name */
    fun modelExists(name: String): Boolean = modelDir(name) != null

    companion object {
        /**
         * The app's own AMP folder. The first look at it moves the models into place ([ModelsMigration.runOnce]), so
         * nothing reads a model from its old folder when the new one could be there.
         */
        val amp: ModelFolders by lazy { ModelFolders(File(getDirectory().toString())).also { ModelsMigration.runOnce(it) } }
    }
}

/**
 * A model named in an AMP: its [name] and the AMP it is looked up in, the app's own unless a test or a bundle hands
 * in another. What `ImportedList.has` and `ImportedList.verify` take
 */
data class AmpModelName(val name: String, val folders: ModelFolders = ModelFolders.amp) {
    /** Its folder, whatever its kind; null when the AMP has none of that name */
    val dir: File? get() = folders.modelDir(name)
}
