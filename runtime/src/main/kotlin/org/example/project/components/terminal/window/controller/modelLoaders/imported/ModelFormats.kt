package org.example.project.components.terminal.window.controller.modelLoaders.imported

import org.example.project.components.terminal.conversion.PicturePrograms
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import modelrt.runtime.AotiModel
import java.io.File
import java.util.zip.ZipFile

/**
 * The kinds of model file the app can be handed, each with the engine that runs it and the word `source.json` uses
 * for it (the same as HfFormat's key). ONNX runs on the app's own ONNX Runtime; the others on a DJL engine whose
 * natives come on first use.
 *
 * A format says itself which files are its own ([claims]), and [order] places it: a scan takes the lowest first, so the
 * supported formats come before the [Foreign] ones. Those are found and imported, but initModel has no loader for them
 * yet, so it warns and stops at their TODO (ModelSupport). Each is an object of its own, loaded on its first use: the
 * foreign ones only when a file of theirs turns up or a source.json names one, see [Companion.foreign].
 */
sealed interface ModelFormat {
    val label: String
    val engine: String
    val word: String
    val order: Int
    val supported: Boolean get() = true

    /**
     * Whether a file named [name] with [extension] (both lower case) is a model of this format, told by its name alone.
     * TorchScript and a SavedModel are told by what is inside them, so they claim nothing here and detectModel tells them
     */
    fun claims(name: String, extension: String): Boolean = false

    data object ONNX : ModelFormat {
        override val label = "ONNX"
        override val engine = "ONNX Runtime"
        override val word = "onnx"
        override val order = 0
        override fun claims(name: String, extension: String) = extension == "onnx"
    }

    data object TORCHSCRIPT : ModelFormat {
        override val label = "TorchScript"
        override val engine = "PyTorch"
        override val word = "torchscript"
        override val order = 1
    }

    data object TENSORFLOW : ModelFormat {
        override val label = "TensorFlow SavedModel"
        override val engine = "TensorFlow"
        override val word = "tensorflow"
        override val order = 2
    }

    data object TFLITE : ModelFormat {
        override val label = "TFLite"
        override val engine = "TFLite"
        override val word = "tflite"
        override val order = 3
        override fun claims(name: String, extension: String) = extension == "tflite"
    }

    /**
     * CoreML: an `.mlpackage` folder (or an `.mlmodel`, or a compiled `.mlmodelc`), as convertModel writes it, on
     * AmieConversion's CoreML runtime (macOS)
     */
    data object COREML : ModelFormat {
        override val label = "CoreML"
        override val engine = "CoreML"
        override val word = "coreml"
        override val order = 4
        override fun claims(name: String, extension: String) = extension == "mlmodel"
    }

    /**
     * An AOTInductor package, as convertModel writes it, on AmieConversion's AOTI runtime (libtorch). A `.pt2` is told by
     * what is inside it: an ExportedProgram is a `.pt2` too, and runs on no runtime as it is
     */
    data object AOTI : ModelFormat {
        override val label = "AOTInductor"
        override val engine = "libtorch (AOTInductor)"
        override val word = "aoti"
        override val order = 5
    }

    /** A format initModel knows of but does not run yet: found, imported and listed, then warned of and refused */
    sealed interface Foreign : ModelFormat {
        override val supported: Boolean get() = false
        override val engine: String get() = "no engine yet"
    }

    data object SAFETENSORS : Foreign {
        override val label = "Safetensors"
        override val word = "safetensors"
        override val order = 10
        override fun claims(name: String, extension: String) = extension == "safetensors"
    }

    /** torch.save pickles: `pytorch_model.bin` and its shards here, a `.pt` or `.pth` that is no TorchScript in detectModel */
    data object PYTORCH_WEIGHTS : Foreign {
        override val label = "PyTorch weights"
        override val word = "pytorch-weights"
        override val order = 11
        private val names by lazy { Regex("""(diffusion_)?pytorch_model(-\d+-of-\d+)?\.bin""") }
        override fun claims(name: String, extension: String) = extension == "bin" && names.matches(name)
    }

    data object GGUF : Foreign {
        override val label = "GGUF"
        override val word = "gguf"
        override val order = 12
        // A vision model's projector is no model by itself: it goes with the GGUF beside it
        override fun claims(name: String, extension: String) = extension == "gguf" && !PicturePrograms.isProjector(name)
    }

    data object KERAS : Foreign {
        override val label = "Keras H5"
        override val word = "keras"
        override val order = 13
        override fun claims(name: String, extension: String) = extension == "h5" || extension == "hdf5" || extension == "keras"
    }

    companion object {
        /**
         * The formats initModel opens, in their order. Built on the first call, not with this companion: a format's own
         * object loads this interface first, and a list built then would hold that object before it is there, a null
         */
        val supportedFormats: List<ModelFormat> by lazy {
            listOf(ONNX, TORCHSCRIPT, TENSORFLOW, TFLITE, COREML, AOTI).also { all ->
                // Their places must not clash, or a scan's order would be a toss-up
                check(all.map { it.order }.toSet().size == all.size) { "two supported model formats share an order" }
            }
        }

        /**
         * The foreign formats, built (and their objects loaded) on the first call only: a scan asks for them when a
         * file has one of [foreignExtensions], and parse when a word is no supported format's
         */
        val foreign: List<Foreign> by lazy { listOf(SAFETENSORS, PYTORCH_WEIGHTS, GGUF, KERAS) }

        /** Every format, supported first; asking for it loads the foreign ones */
        val entries: List<ModelFormat> get() = supportedFormats + foreign

        /** The extensions a foreign format may claim: a file without one never loads them */
        internal val foreignExtensions = setOf("safetensors", "bin", "gguf", "h5", "hdf5", "keras")

        /** The format `source.json` names, by its word or its name in any case; null for anything else */
        fun parse(word: String?): ModelFormat? = word?.trim()?.let { w ->
            fun ModelFormat.named() = this.word.equals(w, true) || toString().equals(w, true)
            supportedFormats.firstOrNull { it.named() } ?: foreign.firstOrNull { it.named() }
        }
    }
}

/** A model of this format at [file] */
fun ModelFormat.candidate(file: File): ModelCandidate = ModelCandidate(this, file)

/**
 * The format whose name claims [name] with [extension] (both lower case): the supported ones are asked first, the
 * foreign ones only for an extension one of them may claim, so any other file never loads them
 */
fun ModelFormat.Companion.claiming(name: String, extension: String): ModelFormat? =
    supportedFormats.firstOrNull { it.claims(name, extension) }
        ?: if (extension in foreignExtensions) foreign.firstOrNull { it.claims(name, extension) } else null

/** What a file or folder is to [ModelFormats.detectModel]: a model an engine may run, or one it refuses */
sealed interface FoundModel

/** One model in a folder: a file, or for a SavedModel the folder that holds `saved_model.pb` */
data class ModelCandidate(val format: ModelFormat, val file: File) : FoundModel

/** A file of the folder that is a model of a sort no engine here runs, and why */
data class RefusedFile(val file: File, val reason: String) : FoundModel

/**
 * The `source.json` an import writes next to the model: where it came from and the format it was taken for. Optional,
 * since a folder may be copied in by hand; every field may be missing.
 */
@Serializable
data class ModelSource(
    val source: String? = null,
    val repo: String? = null,
    val revision: String? = null,
    val format: String? = null,
    val files: List<SourceFile> = emptyList(),
    val downloadedAt: String? = null,
) {
    @Serializable
    data class SourceFile(val path: String, val size: Long? = null)

    /** The format it names, null when it names none the app knows */
    val modelFormat: ModelFormat? get() = ModelFormat.parse(format)

    companion object {
        private val json = Json { ignoreUnknownKeys = true; isLenient = true }

        /** The `source.json` of [dir]; null when there is none or it can't be read, which is as good as none */
        fun read(dir: File): ModelSource? = File(dir, "source.json").takeIf { it.isFile }
            ?.let { runCatching { json.decodeFromString(serializer(), it.readText()) }.getOrNull() }
    }
}

/** What a folder holds: the models an engine could run, the files that are models no engine here runs, and weights alone */
data class FolderScan(
    val dir: File,
    val candidates: List<ModelCandidate>,
    val refused: List<RefusedFile>,
    val weightsOnly: List<File>,
    val source: ModelSource?,
) {
    fun candidatesInFormat(format: ModelFormat): List<ModelCandidate> = candidates.filter { it.format == format }
}

/**
 * Tells a model's format from its files: by extension, and for `.pt` and `.pth`, which PyTorch also uses for a pickle of
 * weights, by looking inside. Reads only what is on disk; no engine is loaded.
 */
object ModelFormats {
    private val torchExtensions = setOf("pt", "pth", "torchscript")
    private val weightExtensions = setOf("safetensors", "gguf", "ggml", "h5", "hdf5", "keras", "ckpt", "msgpack", "npz", "joblib", "pkl", "pickle")
    // Hugging Face's weight files that have an extension of no use to tell them by
    private val weightNames = Regex("""(pytorch_model|tf_model|flax_model|model|diffusion_pytorch_model)(-\d+-of-\d+)?\.(bin|h5|msgpack)""")
    // Folders of a repo that hold no model of the repo's own
    private val skipped = setOf(".git", ".cache", ".huggingface", "__pycache__")

    /** The folders that are one CoreML model each: found as a model, never walked into */
    val coremlFolders = setOf("mlpackage", "mlmodelc")

    const val PROGRAM = "an ExportedProgram (.pt2), which no runtime runs as it is: initModelOptimized converts it to a .pte and runs that, convertModel to CoreML"
    const val PTE = "an ExecuTorch program (.pte): initModelOptimized runs it"

    /**
     * The format of one file or folder; a [RefusedFile] when it is a model no engine here runs, null when it isn't a
     * model at all (a tokenizer, a config, a README)
     */
    fun detectModel(file: File): FoundModel? {
        if (file.isDirectory) return when {
            File(file, "saved_model.pb").isFile -> ModelFormat.TENSORFLOW.candidate(file)
            file.extension.lowercase() in coremlFolders -> ModelFormat.COREML.candidate(file)
            else -> null
        }
        val name = file.name.lowercase()
        val extension = file.extension.lowercase()
        return when {
            // A .pt2 is an AOTInductor package, which runs, or an ExportedProgram, which is converted first
            extension == "pt2" -> if (AotiModel.isPackage(file.toPath())) ModelFormat.AOTI.candidate(file) else RefusedFile(file, PROGRAM)
            extension == "pte" -> RefusedFile(file, PTE)
            name == "saved_model.pb" -> ModelFormat.TENSORFLOW.candidate(file.absoluteFile.parentFile)
            extension == "pb" -> RefusedFile(file, "a frozen TensorFlow graph: TensorFlow is opened as a SavedModel folder (saved_model.pb and variables/) only")
            extension in torchExtensions -> when (torchKind(file)) {
                TorchKind.SCRIPT -> ModelFormat.TORCHSCRIPT.candidate(file)
                // Weights saved with torch.save, not a TorchScript model: foreign, initModel warns of them
                TorchKind.WEIGHTS -> ModelFormat.PYTORCH_WEIGHTS.candidate(file)
                TorchKind.UNREADABLE -> RefusedFile(file, "not a TorchScript archive (a TorchScript file is a zip with the model's code in it)")
            }
            // ONNX and TFLite by their extension, then a foreign format, then weights no format here names
            else -> ModelFormat.claiming(name, extension)?.candidate(file)
                ?: if (extension in weightExtensions || weightNames.matches(name)) RefusedFile(file, WEIGHTS) else null
        }
    }

    /** Every model in [dir] and its subfolders, six levels down: as deep as a Hub repo of many models lays them out (a Piper voice is four down) */
    fun scan(dir: File, depth: Int = 6): FolderScan {
        val candidates = ArrayList<ModelCandidate>()
        val refused = ArrayList<RefusedFile>()
        val weights = ArrayList<File>()
        fun walk(folder: File, level: Int) {
            val children = folder.listFiles().orEmpty().filter { !it.name.startsWith(".") }.sortedBy { it.name }
            children.filter { it.isFile }.forEach { file ->
                when (val found = detectModel(file)) {
                    is ModelCandidate -> if (candidates.none { it.file == found.file }) candidates += found
                    is RefusedFile -> if (found.reason == WEIGHTS) weights += file else refused += found
                    null -> Unit
                }
            }
            // A CoreML package is a folder that is one model
            children.filter { it.isDirectory && it.extension.lowercase() in coremlFolders }.forEach { dir ->
                val found = ModelFormat.COREML.candidate(dir)
                if (candidates.none { it.file == found.file }) candidates += found
            }
            if (level >= depth) return
            children.filter { it.isDirectory && it.name !in skipped && it.extension.lowercase() !in coremlFolders && !File(folder, "saved_model.pb").isFile }.forEach { walk(it, level + 1) }
        }
        walk(dir, 0)
        return FolderScan(dir, candidates.sortedWith(compareBy({ it.format.order }, { preference(dir, it.file) })), refused, weights, ModelSource.read(dir))
    }

    /**
     * Which of several models of one format comes first: a quantized version before the full model and that before
     * another data type ([QuantizedVersions.rank]), `model.onnx` at the top before `onnx/model.onnx`, then the shallower
     * and the shorter name
     */
    private fun preference(dir: File, file: File): String {
        val relative = file.relativeToOrSelf(dir).invariantSeparatorsPath
        val depth = relative.count { it == '/' }
        val plain = file.nameWithoutExtension.lowercase() in setOf("model", "saved_model", "traced", "scripted")
        val version = if (file.name.endsWith(".onnx", ignoreCase = true)) QuantizedVersions.rank(QuantizedVersions.versionOf(file).second) else QuantizedVersions.QUANTIZED.size
        val plainName = plain || QuantizedVersions.versionOf(file).first.lowercase() == "model"
        return "${version.toString().padStart(2, '0')}${if (plainName) 0 else 1}$depth${relative.length.toString().padStart(4, '0')}$relative"
    }

    internal enum class TorchKind { SCRIPT, WEIGHTS, UNREADABLE }

    /**
     * A TorchScript file is a zip with the model's code (`<name>/code/…`) and `constants.pkl`; torch.save writes a zip
     * with `data.pkl` and no code, or before PyTorch 1.6 a bare pickle
     */
    internal fun torchKind(file: File): TorchKind = runCatching {
        ZipFile(file).use { zip ->
            val names = zip.entries().asSequence().map { it.name }.toList()
            when {
                names.any { it.endsWith("/constants.pkl") || it.contains("/code/") } -> TorchKind.SCRIPT
                names.any { it.endsWith("data.pkl") } -> TorchKind.WEIGHTS
                else -> TorchKind.UNREADABLE
            }
        }
    }.getOrElse { if (isPickle(file)) TorchKind.WEIGHTS else TorchKind.UNREADABLE }

    // A pickle starts with the PROTO opcode 0x80 and a protocol number
    private fun isPickle(file: File): Boolean = runCatching {
        file.inputStream().use { val head = ByteArray(2); it.read(head) == 2 && head[0] == 0x80.toByte() && head[1] in 2..5 }
    }.getOrDefault(false)

    internal const val WEIGHTS = "weights only"
}
