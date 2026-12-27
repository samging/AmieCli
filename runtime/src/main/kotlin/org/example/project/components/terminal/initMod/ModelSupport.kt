package org.example.project.components.terminal.initMod

import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.DjlModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelEngines
import java.io.File

/**
 * What initMod does with a model file of one [format]: opens it on its engine, or, for a foreign format (one that is
 * found on the Hub and brought in, but has no loader here yet), warns and stops at its TODO so nothing of it runs.
 * [forFormat] is the one place a format is mapped to how it opens: a format added to [ModelFormat] has to be decided here.
 */
interface ModelSupport {
    val format: ModelFormat

    /** Whether initMod runs it; false for a foreign format, which [open] refuses */
    val supported: Boolean get() = format.supported

    /** Opens [file] as [name], the tokenizer and labels looked for in [homes]; [warn] hears what initMod does not support */
    fun open(name: String, file: File, homes: List<File>, warn: (String) -> Unit = ::warnInternal): InteractionModel

    companion object {
        fun forFormat(format: ModelFormat): ModelSupport = when (format) {
            ModelFormat.ONNX -> OnnxSupport
            // TFLite is refused before it gets here (ModelEngines.missing), as before
            ModelFormat.TORCHSCRIPT, ModelFormat.TENSORFLOW, ModelFormat.TFLITE -> EngineSupport(format)
            ModelFormat.COREML, ModelFormat.AOTI -> NativeSupport(format)
            is ModelFormat.Foreign -> ForeignSupport(format)
        }
    }
}

/** ONNX, on the app's own ONNX Runtime */
object OnnxSupport : ModelSupport {
    override val format = ModelFormat.ONNX
    override fun open(name: String, file: File, homes: List<File>, warn: (String) -> Unit): InteractionModel = openOnnxModel(file.toPath(), homes)
}

/** TorchScript and TensorFlow, on a DJL engine whose natives come on first use */
class EngineSupport(override val format: ModelFormat) : ModelSupport {
    override fun open(name: String, file: File, homes: List<File>, warn: (String) -> Unit): InteractionModel = DjlModel.open(name, format, file, homes)
}

/**
 * CoreML and AOTInductor, the files convertMod writes, on AmieConversion's runtimes as they are: initMod converts
 * nothing. Refused, with the reason, where the runtime isn't there (CoreML off macOS, AOTI without libaoti_runtime)
 */
class NativeSupport(override val format: ModelFormat) : ModelSupport {
    override fun open(name: String, file: File, homes: List<File>, warn: (String) -> Unit): InteractionModel {
        ModelEngines.missing(format)?.let { throw IllegalStateException("$name is ${format.label}, which can't run here: $it") }
        return ModelConversions.open(name, file, homes)
    }
}

/**
 * A foreign format: found and imported, not run. [open] warns, then stops at TODO(), so a script that reaches it fails
 * there with the warning as its message and nothing is loaded.
 */
class ForeignSupport(override val format: ModelFormat.Foreign) : ModelSupport {
    override fun open(name: String, file: File, homes: List<File>, warn: (String) -> Unit): InteractionModel {
        // Not run as it is: initMod converts nothing
        if (format == ModelFormat.GGUF) throw IllegalStateException("$name is a GGUF: ${ModelEngines.missing(format)}")
        val warning = unsupportedWarning(name, format.label)
        warn(warning)
        when (format) {
            // TODO(safetensors): weights alone. Needs the architecture of config.json rebuilt on an engine here, or an export to ONNX on import
            ModelFormat.SAFETENSORS -> TODO(warning)
            // TODO(pytorch-weights): a torch.save pickle needs the model's Python class to load; same route as safetensors
            ModelFormat.PYTORCH_WEIGHTS -> TODO(warning)
            ModelFormat.GGUF -> error("refused above")
            // TODO(keras): Keras H5 needs a TF2 Keras loader; a SavedModel or TFLite export of it opens today
            ModelFormat.KERAS -> TODO(warning)
        }
    }
}

/** The warning initMod gives for [what], a model of [format] it does not run yet */
fun unsupportedWarning(what: String, format: String): String =
    "initMod: warning: $what is $format, a format initMod does not run yet; nothing of it was opened. ${ImportedModels.WORKS}"

private fun warnInternal(message: String) = logInternal(message, LogLevel.ERROR)
