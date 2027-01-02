package org.example.project.components.terminal.window.controller.modelLoaders.bert

import vektor.InteractionModel
import org.example.project.components.terminal.initModel.ModelOpener
import org.example.project.components.terminal.initModel.unsupportedWarning
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.metrics.ModelRequirements
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.modules.modulesDir
import org.example.project.components.terminal.window.controller.modules.readModule
import java.io.File

/**
 * The models initModel opens that run on the BERT models: no name is the bundled NER model, a name the module
 * modelBuilder exported to AMP/models/intents/<name>, its head on the shared encoder. initModel takes them as [all]
 */
object BertOpeners {

    /** initModel() with no name: the bundled BERT NER model. Only a script reaches this, so a block around the call answers for it; a bare initModel() is its own to close */
    val bundledNer: ModelOpener = object : ModelOpener {
        override val kind = "the bundled NER model with no name"
        override fun opens(name: String?) = name == null
        override fun open(name: String?): InteractionModel = nerModel()
    }

    /** initModel("name"): the module modelBuilder exported */
    val intentModule: ModelOpener = object : ModelOpener {
        override val kind = "a model modelBuilder exported to AMP/models/intents by its name"
        override fun opens(name: String?) = name != null
        override fun open(name: String?): InteractionModel = moduleModel(requireNotNull(name) { "a module is opened by its name" })
    }

    /** initModelBounded("name") of such a module: its encoder's weights, all but a few KB of the model, are mapped from a file */
    internal fun boundedModule(name: String): InteractionModel = moduleModel(name, bounded = true)

    val all: List<ModelOpener> = listOf(bundledNer, intentModule)

    private fun nerModel(): InteractionModel {
        val inst = BertOnnxModel(BundledModels.ner)
        val model = object : InteractionModel {
            override val abilities = setOf("run", "tag")

            override fun getStatus(): Any = inst.metadata()

            // One text at a time: each keeps its outputs until the next, and close waits on the same lock
            override fun inference(text: String): List<String> = synchronized(inst) { inst.sayHello(text) }

            override fun close() {
                inst.close()
            }
        }
        return OrtScopes.opened(model, "default model") { inst.session }
    }

    private fun moduleModel(name: String, bounded: Boolean = false): InteractionModel {
        val (dir, manifest) = readModule(name) ?: throw IllegalArgumentException("no model '$name' in ${modulesDir.parentFile.absolutePath}: not an intent, text, speech or imported model; vektor model list shows what is there, vektor hf import <repo> brings one from Hugging Face")
        if (manifest.format != "onnx") {
            val warning = unsupportedWarning("module '$name'", manifest.format)
            logInternal(warning, LogLevel.ERROR)
            // TODO(module formats): modelBuilder exports ONNX heads only; a head in another format needs its loader here
            TODO(warning)
        }
        val missing = ModelRequirements.blockers(dir, manifest)
        check(missing.isEmpty()) { "Module '$name' can't run: ${missing.joinToString("; ") { "${it.name}: ${it.detail}" }}" }

        val headPath = File(dir, manifest.model).absolutePath
        return headModel(name, manifest, bounded) { OrtSessions.open("module:$name", headPath) }.also {
            logInternal("initModel: '$name' session ready (${manifest.input} [${manifest.inputDim}] -> ${manifest.output} [${manifest.outputDim}])")
        }
    }
}
