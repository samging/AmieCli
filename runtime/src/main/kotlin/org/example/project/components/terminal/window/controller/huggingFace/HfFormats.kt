package org.example.project.components.terminal.window.controller.huggingFace

import org.example.project.components.terminal.conversion.PicturePrograms
import org.example.project.components.terminal.window.controller.modelLoaders.imported.QuantizedVersions

/**
 * A format a model is brought in from the Hub as. Each format says everything about itself here: which of a repo's
 * files are its own ([claims]), how those make models ([candidatesFrom]), how the Hub is searched for it ([searchTags],
 * [definingTag]) and where an import ranks it ([importRank]). Nothing else in the import or the search names a format,
 * so a new one is one object implementing this, added to [supportedFormats] or [foreignFormats]:
 *
 * ```
 * object CoreMl : HfFormat {
 *     override val key = "coreml"; override val label = "Core ML"; override val importRank = 4
 *     override val searchTags = listOf("coreml")
 *     override fun claims(file: HfFile) = file.name.lowercase().endsWith(".mlmodel")
 * }
 * ```
 *
 * [key] is what `source.json` says (ModelFormat's word), [label] what the page shows. A foreign format
 * ([HfForeignFormat]) is found and imported all the same, and initModel warns of it and refuses until it has a loader.
 */
interface HfFormat {
    val key: String
    val label: String

    /** Where an import ranks it when nobody chose: the lowest is taken, so the supported formats rank below the foreign ones */
    val importRank: Int

    /** Whether initModel opens it */
    val supported: Boolean get() = true

    /** The Hub tags a search for it asks for, merged */
    val searchTags: List<String>

    /** A Hub tag that by itself says a repo has a file of this format; null when its tags may mean another kind of file too */
    val definingTag: String? get() = null

    /** Other words a script or the command line may write for it, besides [key] and [label] */
    val aliases: Set<String> get() = emptySet()

    /** The label, and for a format initModel does not run yet that it doesn't: "Safetensors (not supported yet)" */
    val shown: String get() = if (opener == null) "$label (not supported yet)" else label

    /** The function that opens it; null for a format nothing runs yet */
    val opener: String? get() = if (supported) "initModel" else null

    /** Which of a repo's files of this format an import takes when nobody chose: the lowest */
    fun rank(candidate: HfCandidate): Int = QuantizedVersions.rank(candidate.variant)

    /** Whether [file], by its path as the Hub lists it, is a model file of this format */
    fun claims(file: HfFile): Boolean

    /** The models the files it [claimed] make, each with the files of [all] it can't run without; one per file unless a format says otherwise */
    fun candidatesFrom(claimed: List<HfFile>, all: List<HfFile>): List<HfCandidate> = claimed.map { HfCandidate(this, it) }

    /** ONNX, with its external data and the `.onnx.json` a Piper voice keeps its settings in; the variant its name says */
    object ONNX : HfFormat {
        override val key = "onnx"
        override val label = "ONNX"
        override val importRank = 0
        override val searchTags = listOf("onnx")
        override val definingTag = "onnx"
        private val variantSuffix = Regex("_(quantized|quant|int8|uint8|int4|fp16|q4f16|q4|q8|bnb4|o[1-4])$", RegexOption.IGNORE_CASE)

        override fun claims(file: HfFile) = file.name.lowercase().endsWith(".onnx")

        private fun owns(model: String, other: String) =
            other == "$model.data" || other.startsWith("${model}_data") || other == "$model.json" || other == model.dropLast(5) + ".data"

        /** Weights of no model's name (`weights.data`) are of each beside them: only the model itself says which it reads */
        private fun shared(claimed: List<HfFile>, f: HfFile, o: HfFile): Boolean {
            val dir = f.path.substringBeforeLast('/', "")
            return o.name.lowercase().let { it.endsWith(".data") || it.endsWith("_data") } && o.path.substringBeforeLast('/', "") == dir &&
                claimed.none { owns(it.path, o.path) }
        }

        override fun candidatesFrom(claimed: List<HfFile>, all: List<HfFile>) = claimed.map { f ->
            HfCandidate(
                this, f,
                all.filter { o -> o.path != f.path && (owns(f.path, o.path) || shared(claimed, f, o)) },
                variantSuffix.find(f.name.dropLast(5))?.groupValues?.get(1)?.lowercase(),
            )
        }
    }

    /** A `.pt` or `.pth` the Hub lists: TorchScript or weights, which only its contents tell, so it is taken for TorchScript here */
    object TORCHSCRIPT : HfFormat {
        override val key = "torchscript"
        override val label = "TorchScript"
        override val importRank = 1
        override val searchTags = listOf("pytorch")
        override fun claims(file: HfFile) = file.name.lowercase().let { it.endsWith(".pt") || it.endsWith(".pth") }
    }

    /** A SavedModel: `saved_model.pb` with its `variables/` and `assets/` */
    object TENSORFLOW : HfFormat {
        override val key = "tensorflow"
        override val label = "TensorFlow SavedModel"
        override val importRank = 2
        // The Hub's `tf` repos are nearly all tf_model.h5 Keras weights; the SavedModels are tagged tf-keras
        override val searchTags = listOf("tf-keras", "tf")
        override val aliases = setOf("tf")
        override fun claims(file: HfFile) = file.name.lowercase() == "saved_model.pb"

        override fun candidatesFrom(claimed: List<HfFile>, all: List<HfFile>) = claimed.map { f ->
            val dir = if (f.dir.isEmpty()) "" else "${f.dir}/"
            HfCandidate(this, f, all.filter { o ->
                o.path.startsWith("${dir}variables/") || o.path.startsWith("${dir}assets/") || o.path == "${dir}fingerprint.pb" || o.path == "${dir}keras_metadata.pb"
            })
        }
    }

    object TFLITE : HfFormat {
        override val key = "tflite"
        override val label = "TFLite"
        override val importRank = 3
        override val searchTags = listOf("tflite")
        override val definingTag = "tflite"
        // Imported, but refused by initModel: DJL has no TFLite engine here (ModelEngines), so a search says so
        override val shown = "TFLite (no runtime here, convert to ONNX)"
        override fun claims(file: HfFile) = file.name.lowercase().endsWith(".tflite")
    }

    object SAFETENSORS : HfForeignFormat("safetensors", "Safetensors", 10, listOf("safetensors"), definingTag = "safetensors") {
        override fun claims(file: HfFile) = file.name.lowercase().endsWith(".safetensors")
    }

    object PYTORCH_WEIGHTS : HfForeignFormat("pytorch-weights", "PyTorch weights", 11, listOf("pytorch")) {
        override fun claims(file: HfFile) = file.name.lowercase().let { it.endsWith(".bin") && (it.startsWith("pytorch_model") || it.startsWith("diffusion_pytorch_model")) }
    }

    object GGUF : HfForeignFormat("gguf", "GGUF", 9, listOf("gguf"), definingTag = "gguf") {
        // Before the weights beside it (rank 10 on), which nothing here runs
        override val shown = "GGUF"
        override val opener = "initModelOptimized"

        // Not a model by themselves: a vision model's projector, the statistics a quantization was made with
        private val parts = Regex("(^|[-_.])(mmproj|imatrix)([-_.]|$)")
        override fun claims(file: HfFile) = file.name.lowercase().let { it.endsWith(".gguf") && !parts.containsMatchIn(it) }

        /** The projectors read so far ([PicturePrograms]) go with their model, 16 bits before 8; another model's would be a download for nothing */
        private val read = Regex("granite-?docling|smolvlm-", RegexOption.IGNORE_CASE)
        override fun candidatesFrom(claimed: List<HfFile>, all: List<HfFile>) = super.candidatesFrom(claimed, all).map { c ->
            val beside = all.filter { it.dir == c.main.dir && it.name.endsWith(".gguf", ignoreCase = true) && PicturePrograms.isProjector(it.name) && read.containsMatchIn(it.name) }
            c.copy(parts = c.parts + listOfNotNull(beside.minByOrNull { if ("f16" in it.name.lowercase()) 0 else 1 }))
        }

        /** 8 bits first, as its program keeps them; then finer to coarser, and the full ones (twice the download) before the coarse */
        private val order = listOf("Q8_0", "Q8_K_XL", "Q6_K", "Q6_K_XL", "Q5_K_M", "Q5_K_XL", "Q5_K_S", "Q5_0", "Q5_1", "F16", "FP16", "BF16", "Q4_K_M", "Q4_K_XL", "Q4_K_S", "Q4_0", "Q4_1", "F32")
        override fun rank(candidate: HfCandidate): Int {
            val name = candidate.main.name.uppercase().removeSuffix(".GGUF")
            return order.indices.filter { name.endsWith(order[it]) && name.getOrNull(name.length - order[it].length - 1).let { c -> c == null || !c.isLetterOrDigit() } }.minOrNull() ?: order.size
        }
    }

    object KERAS : HfForeignFormat("keras", "Keras H5", 13, listOf("keras", "tf"), definingTag = "keras") {
        override fun claims(file: HfFile) = file.name.lowercase().let { it.endsWith(".h5") || it.endsWith(".keras") }
    }

    companion object {
        /** The formats initModel opens, in the order an import prefers them */
        val supportedFormats: List<HfFormat> = listOf(ONNX, TORCHSCRIPT, TENSORFLOW, TFLITE)

        /** The formats found and imported that initModel does not run yet; built on the first call */
        val foreignFormats: List<HfFormat> by lazy { listOf(SAFETENSORS, PYTORCH_WEIGHTS, GGUF, KERAS) }

        /** Every format, supported first */
        val allFormats: List<HfFormat> get() = supportedFormats + foreignFormats

        /** The format `source.json` names by its key; null for one the app does not know */
        fun fromSourceKey(key: String?): HfFormat? = key?.let { k -> allFormats.firstOrNull { it.key == k } }

        /** The format a repo's [tag] by itself says it has; null when the tag may mean more than one */
        fun fromDefiningTag(tag: String): HfFormat? = allFormats.firstOrNull { it.definingTag == tag }
    }
}

/**
 * A format initModel knows of but does not run yet: imported and listed, then warned of and refused. The shards of one
 * file (`model-00001-of-00004.safetensors` …) make one model, with the index that maps them.
 */
abstract class HfForeignFormat(
    override val key: String,
    override val label: String,
    override val importRank: Int,
    override val searchTags: List<String>,
    override val definingTag: String? = null,
) : HfFormat {
    override val supported: Boolean get() = false

    override fun candidatesFrom(claimed: List<HfFile>, all: List<HfFile>): List<HfCandidate> =
        claimed.groupBy { f -> HfListing.SHARD.find(f.path)?.let { m -> "${m.groupValues[1]}${m.groupValues[3]}" } ?: f.path }
            .map { (base, files) ->
                val shards = files.sortedBy { it.path }
                val index = all.filter { it.path == "$base.index.json" && shards.size > 1 }
                HfCandidate(this, shards.first(), shards.drop(1) + index)
            }

    override fun toString(): String = label
}
