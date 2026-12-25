package org.example.project.components.terminal.window.controller.modelLoaders.imported

import java.io.File
import kotlinx.serialization.json.JsonObject
import modelrt.digest.ImageHints
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec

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

    private fun image(inputs: List<TensorSpec>): TensorSpec? = inputs.singleOrNull { it.shape?.size == 4 && it.type in FLOATS }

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
                spec.name == image.name -> prep.image(photo, shape, axis)
                spec.name == "pixel_mask" -> {
                    // DETR's exports fix it at 64 by 64, whatever the photo
                    val h = spec.shape?.getOrNull(1)?.takeIf { it > 0 } ?: height
                    val w = spec.shape?.getOrNull(2)?.takeIf { it > 0 } ?: width
                    Tensor.of(LongArray((h * w).toInt()) { 1 }, 1, h, w)
                }
                spec.name == "orig_target_sizes" -> Photo.read(photo).let { Tensor.of(longArrayOf(it.height.toLong(), it.width.toLong()), 1, 2) }
                else -> throw IllegalArgumentException("$name has an input '${spec.name}' that a photo can't fill; run(mapOf(…)) gives it tensors")
            }
        }
    }

    /** A classifier's `label:probability` lines, most likely first; for any other model, what each output is: run(...) gives the numbers */
    fun answer(out: Map<String, Tensor>, labels: Map<Int, String>): List<String> {
        val rows = out.values.filter { it.shape.size == 2 && it.shape[0] == 1L && it.data is FloatArray }
        // TensorFlow's label lists begin with a background that a model converted from them may not have
        fun fits(t: Tensor) = t.shape[1].toInt() == labels.size || (t.shape[1].toInt() == labels.size - 1 && labels[0] == "background")
        val scores = rows.firstOrNull { labels.isNotEmpty() && fits(it) } ?: rows.singleOrNull().takeIf { out.size == 1 }
        if (scores != null) {
            val classes = scores.shape[1].toInt()
            val names = if (!fits(scores)) emptyMap() else if (classes == labels.size) labels else (0 until classes).associateWith { labels[it + 1] ?: "$it" }
            return ModelText.classScores(scores.data as FloatArray, names)
        }
        return out.map { (name, t) -> "$name ${t.type} ${t.shape}" }
    }

    private val FLOATS = setOf("float32", "float16", "bfloat16")

    /** Without a preprocessor_config.json: resized to the model's size, 0 to 1, as detectors take photos */
    private val PLAIN = Preprocessor(JsonObject(mapOf("size" to JsonObject(emptyMap()), "do_normalize" to kotlinx.serialization.json.JsonPrimitive(false))))
}
