package org.example.project.components.terminal.window.controller.modelLoaders.imported

import java.io.File
import kotlin.math.roundToInt
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import modelrt.digest.ImageHints
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import vektor.typeName
import vektor.tensorOf
import vektor.shape
import vektor.isFloat
import vektor.floats
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import ai.onnxruntime.OnnxJavaType

/**
 * A photo given to a model of one session: `inference("photo.jpg")`. The image input is the one of four dimensions; its
 * size and channels are what the model declares, and what it leaves open is read from its weights and configs
 * ([ImageHints]). The two other inputs detectors have are filled too: the mask of a photo that was not padded, and its size.
 */
internal object PhotoInput {
    /** Whether a model of these [inputs] can be given a photo */
    fun takes(inputs: List<TensorSpec>): Boolean = image(inputs) != null

    /** The file [text] names when these [inputs] take a photo; null when they don't or it is no image file */
    fun named(text: String, inputs: List<TensorSpec>): File? = if (image(inputs) == null) null else Photo.named(text)

    private fun image(inputs: List<TensorSpec>): TensorSpec? = inputs.singleOrNull { it.shape?.size == 4 && it.type in PIXELS }

    /** What each of [inputs] gets for [photo]. [model] is the .onnx its open sizes are read from; [homes] hold its preprocessor_config.json */
    fun feeds(name: String, photo: File, inputs: List<TensorSpec>, model: File?, homes: List<File>): Map<String, Any> {
        val image = requireNotNull(image(inputs)) { "$name takes no photo" }
        val declared = image.shape!!
        val hints = if (model?.extension == "onnx") ImageHints.of(model.toPath()) else ImageHints.NONE
        val shape = hints.fill(image.name, declared)
        val axis = hints.channels[image.name]?.axis ?: if (shape[3] in 1L..4L && shape[1] !in 1L..4L) 3 else 1
        val prep = Preprocessor.of(homes)?.takeIf { it.kind == Preprocessor.Kind.IMAGE } ?: PLAIN
        val (height, width) = if (axis == 1) shape[2] to shape[3] else shape[1] to shape[2]
        return inputs.associate { spec ->
            spec.name to when {
                // Bytes are the photo's own values, 0 to 255: such a model scales them itself
                spec.name == image.name && spec.type == "uint8" -> Preprocessor(JsonObject(prep.config + AS_IT_IS)).image(photo, shape, axis).use { t ->
                    val values = t.floats()
                    OrtFeeds.tensor(ByteArray(values.size) { values[it].roundToInt().coerceIn(0, 255).toByte() }, t.info.shape, OnnxJavaType.UINT8)
                }
                spec.name == image.name -> prep.image(photo, shape, axis)
                spec.name == "pixel_mask" -> {
                    // DETR's exports fix it at 64 by 64, whatever the photo
                    val h = spec.shape?.getOrNull(1)?.takeIf { it > 0 } ?: height
                    val w = spec.shape?.getOrNull(2)?.takeIf { it > 0 } ?: width
                    tensorOf(LongArray((h * w).toInt()) { 1 }, 1, h, w)
                }
                spec.name == "orig_target_sizes" -> Photo.read(photo).let { tensorOf(longArrayOf(it.height.toLong(), it.width.toLong()), 1, 2) }
                else -> throw IllegalArgumentException("$name has an input '${spec.name}' that a photo can't fill; run(mapOf(…)) gives it tensors")
            }
        }
    }

    /** A classifier's `label:probability` lines, most likely first; for any other model, what each output is: run(...) gives the numbers */
    fun answer(out: Map<String, OnnxTensor>, labels: Map<Int, String>): List<String> {
        val rows = out.values.filter { it.shape.size == 2 && it.shape[0] == 1L && it.isFloat && it.info.type != OnnxJavaType.DOUBLE }
        // TensorFlow's label lists begin with a background that a model converted from them may not have
        fun fits(t: OnnxTensor) = t.shape[1].toInt() == labels.size || (t.shape[1].toInt() == labels.size - 1 && labels[0] == "background")
        val scores = rows.firstOrNull { labels.isNotEmpty() && fits(it) } ?: rows.singleOrNull().takeIf { out.size == 1 }
        if (scores != null) {
            val classes = scores.shape[1].toInt()
            val names = if (!fits(scores)) emptyMap() else if (classes == labels.size) labels else (0 until classes).associateWith { labels[it + 1] ?: "$it" }
            return ModelText.classScores(scores.floats(), names)
        }
        return out.map { (name, t) -> "$name ${t.typeName} ${t.shape}" }
    }

    private val PIXELS = setOf("float32", "float16", "bfloat16", "uint8")

    private val AS_IT_IS = mapOf("do_rescale" to JsonPrimitive(false), "do_normalize" to JsonPrimitive(false))

    /** Without a preprocessor_config.json: resized to the model's size, 0 to 1, as detectors take photos */
    private val PLAIN = Preprocessor(JsonObject(mapOf("size" to JsonObject(emptyMap()), "do_normalize" to JsonPrimitive(false))))
}
