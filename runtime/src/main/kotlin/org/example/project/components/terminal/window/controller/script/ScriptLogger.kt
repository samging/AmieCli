package org.example.project.components.terminal.window.controller.script

import org.example.project.components.terminal.window.controller.sourceFile.Datasets
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.conversion.MergeDebug
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.util.treeFiles
import org.example.project.components.terminal.conversion.ConvertedModel
import org.example.project.components.terminal.initModelOptimized.InitModelOptimized
import org.example.project.components.terminal.initModelOptimized.OptimCall
import org.example.project.components.terminal.initModelOptimized.Optimized
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.sandbox.NotOpened
import org.example.project.components.terminal.window.controller.sandbox.ErrorHelp
import kotlinx.coroutines.runBlocking
import vektor.InteractionModel
import java.nio.file.Path
import org.example.project.components.terminal.window.controller.console.logToConsole
import org.example.project.components.terminal.window.controller.ResponseDto
import org.example.project.components.terminal.window.controller.envBuilder.BuildSettings
import org.example.project.components.terminal.window.controller.envBuilder.SettingsEnv
import org.example.project.components.terminal.window.controller.sourceFile.readSourceFile
import java.time.Instant
import org.example.project.components.terminal.window.controller.sourceFile.DataSource
import org.example.project.components.terminal.window.controller.sourceFile.info
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.pluginEngine.JarPackages
import org.example.project.components.terminal.window.controller.runtime.AccessLog
import org.example.project.components.terminal.window.controller.modules.MetricsReport
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.modules.ModelGroups
import org.example.project.components.terminal.window.controller.modules.ModelSwarm
import org.example.project.components.terminal.window.controller.huggingFace.HfImports
import org.example.project.components.terminal.window.controller.huggingFace.HuggingFaceScript
import org.example.project.components.terminal.window.controller.runtime.Adapter
import org.example.project.components.terminal.window.controller.runtime.AdapterSettings
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.components.terminal.window.controller.runtime.ModelServer
import org.example.project.components.terminal.window.controller.modules.OrtJob
import org.example.project.components.terminal.window.controller.modules.OrtJobs
import org.example.project.components.terminal.window.controller.modules.OrtLater
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ScriptRuns
import org.example.project.components.terminal.window.controller.modules.SessionMod
import org.example.project.components.terminal.window.controller.modules.SharedModels
import org.example.project.components.terminal.window.controller.runtime.readServing
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.Architecture
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.BuildOptions
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.EmbeddingCache
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.FineTuneOptions
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.FineTunePlan
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.LabelQueue
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.PickStrategy
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.SEARCH_HIDDEN
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.SEARCH_RATES
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.calibrateClassifier
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.fineTuneClassifier
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.parseLabeledData
import org.example.project.components.terminal.window.controller.modules.ModelVersions
import org.example.project.components.terminal.window.controller.modules.moduleExists
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modules.hasModule
import org.example.project.components.terminal.window.controller.modules.readModule
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.planFineTune as workOutFineTune
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.regradeQueue as gradeQueueAgain
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.searchSpace as searchHeads
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.teach as writeCorrection
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.textsToLabel as writeTextsToLabel
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.export.ExportCommand
import java.io.File
import org.example.project.components.terminal.window.controller.export.ExportFailed
import org.example.project.components.terminal.window.controller.export.ExportMode
import org.example.project.components.terminal.window.controller.export.ExportOptions
import org.example.project.components.terminal.window.controller.export.ScriptExporter
import org.example.project.components.terminal.window.controller.console.ErrorTerminal
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.models.planBlocks
import org.example.project.components.terminal.window.controller.models.planLines
import org.example.project.components.terminal.window.controller.models.queueLines
import vektor.line
import ai.onnxruntime.OnnxTensor

/**
 * A stable interface for logging from scripts.
 * Defined in a separate file to ensure it's a top-level class with stable visibility.
 */
interface ScriptLogger : vektor.ByValue {
    fun log(message: String, level: LogLevel = LogLevel.INFO)
    fun info(message: String) = log(message, LogLevel.INFO)
    fun error(message: String) = log(message, LogLevel.ERROR)
    fun data(message: String) = log(message, LogLevel.DATA)
    /** Any value, as console lines: log(pkg.run("x")) prints every answer. A list or an array is one element a line, a map key: value */
    fun log(message: Any?, level: LogLevel = LogLevel.INFO) = log(consoleText(message), level)
    fun info(message: Any?) = info(consoleText(message))
    fun error(message: Any?) = error(consoleText(message))
    fun data(message: Any?) = data(consoleText(message))
    /**
     * Named entities in the text with the bundled BERT NER model: one tag per token (O, B-PER, I-ORG, …), printed
     * and returned. A one-off: the model is opened and closed for the call. For many texts open it once with initModel()
     */
    fun namedEntities(text: String): List<String>
    fun initModel() : InteractionModel
    /**
     * The session of the ONNX module modelBuilder exported to AMP/models/intents/<modelName>: the one already open on it
     * when there is one, else a new one. For a name ending in .jar, a new instance of that package jar every
     * call (env, AMP/pluginDir, a path, or fetched from the Vektor server), called with run(text) / answer(text)
     * Whisper and the voices are models too: initModel("whisper") and initModel("voice") are the ones speech.properties
     * names, initModel("whisper-base.en") a folder of its models. .answer(wav) says what was said, .answer(text) where
     * the spoken text is; one session each, held by the block around it and ended by Terminate like any other.
     * After those, a model brought in from outside: initModel("<name>") opens AMP/models/<type>/<name>, a Hugging Face
     * repo or a folder copied in, and initModel(File("/path/model.pt")) a model file or folder, as importModel does.
     * ONNX runs on the bundled runtime, TorchScript (.pt, .pth, .torchscript) on PyTorch and a TensorFlow SavedModel
     * folder on TensorFlow, whose natives are downloaded on their first use on a machine; a folder of several formats
     * opens its ONNX, else the format its source.json names, else the first that runs here, and says which. Such a
     * model takes text when a tokenizer.json is next to it, answers the labels of its config.json, and takes tensors:
     * .inputs, .outputs, .run(floatArrayOf(…)), .run(longArrayOf(…)), .run(mapOf("name" to values)). Each call opens a
     * new one. TFLite and frozen graphs are refused, with what would work. Foreign formats brought in from the Hub
     * (Safetensors, PyTorch weights, Keras H5) are not supported yet: initModel warns of them and stops (a TODO). A GGUF is
     * initModelOptimized's, which converts it.
     * Every kind is listed on the Models page, where any session can be terminated. One that lacks something it
     * needs is refused, with everything it lacks in the message: nothing of it is opened.
     * Every model is checked the first time it opens with the files it has (ModelChecks): zeros in the shapes it
     * declares, a text of its kind, and an answer in the background. One that passes is recorded as checked in
     * AMP/models/checks.json and opens at once after; one that fails is closed and refused, now and on every initModel,
     * until its files change or `vektor model check <name>` checks it again.
     * initModel converts nothing: ONNX runs on ONNX Runtime as it is, and what convertModel wrote that is no .pte on
     * AmieConversion's runtimes: a CoreML .mlpackage (macOS) and an AOTInductor .pt2 (libtorch), checked like any
     * other model. A .pte is initModelOptimized's, which converts to ExecuTorch and runs it
     */
    fun initModel(modelName: String): InteractionModel = checkedOpen(ModelChecks.nameOnly(modelName, "initModel"))
    /** The model file or folder [model], or a package jar, opened as the other initModel opens a name: initModel(File("model.onnx")) */
    fun initModel(model: File): InteractionModel = checkedOpen(pathOf(model))

    /** [file] as the rest of the app names a model outside AMP: its whole path, ~/ at home */
    private fun pathOf(file: File): String = ImportedModels.expand(file.path).absolutePath

    private fun checkedOpen(name: String): InteractionModel {
        // A package jar is code, not a model: opened as it is, not checked
        if (name.endsWith(".jar", ignoreCase = true)) return OrtScopes.opened(JarPackages.open(name)).also { ScriptRuns.opened("package:${it.id}") }
        // Every model is checked once for the files it has (ModelChecks): one that failed isn't opened again
        val target = ModelChecks.targetOf(name) ?: kotlin.error("no check target for $name")
        ModelChecks.refuseIfFailed(target)
        val model = opened(name)
        // Marked as checked: no tests, as openModel. Opening can change its files (a quantized version takes the full one's place): the target is looked at again
        return ModelChecks.checked(ModelChecks.targetOf(name) ?: target, model, say = { log(it) })
    }
    /**
     * The model [modelName] names, as initModel opens it but without its tests: it reads the mark in AMP/models/checks.json
     * and opens what is marked as checked. A model that was never checked, failed, or whose files have changed since is
     * refused (ModelNotCheckedException): initModel checks it and marks it. The mark is of this machine's AMP folder
     */
    fun openModel(modelName: String): InteractionModel = markedOpen(ModelChecks.nameOnly(modelName, "openModel"))
    /** The model file or folder [model], opened as the other openModel opens a name */
    fun openModel(model: File): InteractionModel = markedOpen(pathOf(model))

    private fun markedOpen(name: String): InteractionModel {
        val target = ModelChecks.targetOf(name) ?: throw IllegalArgumentException("openModel(\"$name\"): a package jar is code, which is never checked; initModel(\"$name\") opens it")
        ModelChecks.requireChecked(target)
        return opened(name)
    }

    /**
     * The model [modelName] names opened with no check at all: no test, no look at AMP/models/checks.json, so also one that
     * failed there or whose test crashed. For a model you know is fine. It asks nothing and marks nothing: initModel still tests it
     */
    fun initModelForce(modelName: String): InteractionModel = forcedOpen(ModelChecks.nameOnly(modelName, "initModelForce"))
    /** The model file or folder [model], opened as the other initModelForce opens a name */
    fun initModelForce(model: File): InteractionModel = forcedOpen(pathOf(model))

    private fun forcedOpen(name: String): InteractionModel = if (name.endsWith(".jar", ignoreCase = true)) checkedOpen(name) else opened(name)

    /** The model of [name], held by the block around the call; nothing is checked here */
    private fun opened(name: String): InteractionModel {
        val builtHere = hasModule(name) || TextModels.has(name)
        // A format initModel does not run yet is warned of in the script's own console before it stops at its TODO
        val warn: (String) -> Unit = { log(it, LogLevel.ERROR) }
        return when {
            !builtHere && ImportedModels.has(name) -> ImportedModels.held(ImportedModels.open(name = name, warn = warn))
            !builtHere && ImportedModels.looksLikePath(name) -> ImportedModels.held(ImportedModels.open(path = ImportedModels.expand(name), warn = warn))
            else -> {
                val (session, opened) = ModelSessions.acquire(name)
                OrtScopes.opened(session, opened).also { ScriptRuns.opened("model:${it.id}") }
            }
        }
    }
    /**
     * The model [modelName] names (an imported model; a file is given as a File: ONNX, TorchScript .pt, ExportedProgram .pt2, .pte or GGUF) on
     * ExecuTorch when it can be; an 8-bit ONNX stays on ONNX Runtime, which runs it many times faster. AmieConversion digests it (the ONNX IR and opset, its inputs, outputs and operators) and
     * its rules plan the route; a `when` on the plan converts it (ONNX -> .pt2 -> .pte + .ptd, .pt2 -> .pte + .ptd, a .pte
     * as it is; kept in AMP/models/ptdPte/<name> and never converted again while its source is unchanged) or, for ONNX the rules or the converter rule out, opens it on ONNX
     * Runtime as initModel does and says why. The first open of a program checks it: it must answer as its source does
     * (ONNX on ONNX Runtime, a .pt2 in PyTorch), then pass the checks initModel runs (AMP/models/checks.json). It answers as
     * initModel's models do; its shapes are fixed by the conversion: [inputShape] for the first input, else the rules' sizes
     * for open dimensions (batch 1, [sequenceLength] tokens). [backend] is "xnnpack" or "portable", [dtype] "float32",
     * "float16" or "bfloat16". A GGUF (Gemma 3, Qwen, Llama, SmolLM...), imported or a File, is a text model: converted
     * once (GGUF -> .pt2 -> .pte), checked against its own weights, then it chats with answer(text)
     */
    fun initModelOptimized(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimOpen(ModelChecks.nameOnly(modelName, "initModelOptimized"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** The model file or folder [model], opened as the other initModelOptimized opens a name: initModelOptimized(File("gemma.gguf")) */
    fun initModelOptimized(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimOpen(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    private fun optimOpen(modelName: String, options: OptimOptions, from: String?): InteractionModel = when (val opened = try {
        InitModelOptimized.open(modelName, options, say = { log(it) }, from = from)
    } catch (e: ModelCheckFailedException) {
        // A text model whose program is broken runs as initModel runs it (one only less exact runs, with a warning)
        if (!TextModels.has(modelName)) throw e
        log("initModelOptimized: $modelName runs on ONNX Runtime, not ExecuTorch: ${e.reason}")
        return checkedOpen(modelName)
    }) {
        is Optimized.OnOnnxRuntime -> {
            log("initModelOptimized: ${opened.source.name} runs on ONNX Runtime, not ExecuTorch: ${opened.reasons.joinToString("; ")}")
            checkedOpen(modelName)
        }
        else -> onExecuTorch(modelName, opened)
    }
    /**
     * What initModelOptimized made of [modelName] with the same options, opened again without its tests: it reads the mark in
     * AMP/models/checks.json, and digests, converts and compares nothing. What initModelOptimized runs on ONNX Runtime is opened as
     * openModel does. Refused (ModelNotCheckedException) without the mark, or when the model or its program has changed since
     */
    fun openModelOptimized(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimReopen(ModelChecks.nameOnly(modelName, "openModelOptimized"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** What initModelOptimized made of the file or folder [model], opened as the other openModelOptimized opens a name */
    fun openModelOptimized(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimReopen(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    private fun optimReopen(modelName: String, options: OptimOptions, from: String?): InteractionModel = InitModelOptimized.reopen(modelName, options, say = { log(it.replaceFirst("initModelOptimized:", "openModelOptimized:")) }, from = from)
        ?.let { onExecuTorch(modelName, it) } ?: markedOpen(modelName)

    /**
     * initModelOptimized with no check at all: its program is not compared with its source and not tested, and one that failed
     * before is made again and opened. It asks nothing and marks nothing: initModelOptimized still tests it. What can't be
     * converted runs on ONNX Runtime, as initModelForce opens it
     */
    fun initModelOptimizedForce(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimForced(ModelChecks.nameOnly(modelName, "initModelOptimizedForce"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** The model file or folder [model], opened as the other initModelOptimizedForce opens a name */
    fun initModelOptimizedForce(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = optimForced(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    /**
     * The model on ExecuTorch as initModelOptimized opens it, with its memory bounded: what ExecuTorch packs of its weights is in
     * a file and mapped from it, not in memory, so the system drops it when it needs the memory and reads it again. It answers
     * the same. A model of modelBuilder stays on ONNX Runtime: its encoder, which is all but a few KB of it, is mapped from a file in
     * AMP/models/.packed. The first open writes the file, hidden beside the program in AMP/models/ptdPte/<name> and about as big as it,
     * and later ones use it, in any process. Converted, checked and marked with initModelOptimized: what either did, the other
     * takes. It never opens a model whose weights are in memory: one that runs on ONNX Runtime only, or has no room on the disk
     * for the file, is refused with the reason. Converting a model the first time takes the memory it takes
     */
    fun initModelBounded(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedOpen(ModelChecks.nameOnly(modelName, "initModelBounded"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** The model file or folder [model], opened as the other initModelBounded opens a name: initModelBounded(File("gemma.gguf")) */
    fun initModelBounded(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedOpen(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    private fun boundedOpen(modelName: String, options: OptimOptions, from: String?): InteractionModel =
        if (isBuilt(modelName)) builtBounded(modelName, options, from, "initModelBounded") { target, open ->
            ModelChecks.refuseIfFailed(target)
            ModelChecks.checked(target, open(), say = { log(it.replaceFirst("initModel:", "initModelBounded:")) })
        }
        else bounded(modelName, InitModelOptimized.open(modelName, options, say = { log(it) }, from = from, by = OptimCall.BOUNDED))

    /** A model of modelBuilder, its head on an encoder, both on ONNX Runtime */
    private fun isBuilt(modelName: String) = hasModule(modelName) && !TextModels.has(modelName)

    /** Such a model with its encoder bounded, which answers as initModel's does: one mark says of both that they were checked */
    private fun builtBounded(modelName: String, options: OptimOptions, from: String?, call: String, checked: (ModelChecks.Target, open: () -> InteractionModel) -> InteractionModel): InteractionModel {
        require(options == OptimOptions() && from == null) { "$call(\"$modelName\"): a model of modelBuilder takes no inputShape, backend, dtype, sequenceLength or from: it isn't converted" }
        val target = ModelChecks.targetOf(modelName) ?: kotlin.error("no check target for $modelName")
        return checked(target) { ModelSessions.acquireBounded(modelName).let { (session, opened) -> OrtScopes.opened(session, opened).also { ScriptRuns.opened("model:${it.id}") } } }
    }

    /**
     * What initModelBounded or initModelOptimized made of [modelName] with the same options, opened bounded without its tests, as
     * openModelOptimized opens it. Refused (ModelNotCheckedException) without the mark, or when the model or its program has changed
     */
    fun openModelBounded(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedReopen(ModelChecks.nameOnly(modelName, "openModelBounded"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** The model file or folder [model], opened as the other openModelBounded opens a name */
    fun openModelBounded(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedReopen(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    private fun boundedReopen(modelName: String, options: OptimOptions, from: String?): InteractionModel =
        if (isBuilt(modelName)) builtBounded(modelName, options, from, "openModelBounded") { target, open ->
            ModelChecks.requireChecked(target, "openModelBounded", "initModelBounded")
            open()
        }
        else InitModelOptimized.reopen(modelName, options, say = { log(it.replaceFirst("initModelBounded:", "openModelBounded:")) }, from = from, by = OptimCall.BOUNDED)
            ?.let { bounded(modelName, it, "openModelBounded") } ?: throw notBounded(modelName, "openModelBounded", emptyList())

    /** initModelBounded with no check at all, as initModelOptimizedForce is initModelOptimized with none: it asks nothing and marks nothing */
    fun initModelBoundedForce(
        modelName: String, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedForced(ModelChecks.nameOnly(modelName, "initModelBoundedForce"), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)
    /** The model file or folder [model], opened as the other initModelBoundedForce opens a name */
    fun initModelBoundedForce(
        model: File, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
        from: String? = null,
    ): InteractionModel = boundedForced(pathOf(model), OptimOptions.of(inputShape, backend, dtype, sequenceLength), from)

    private fun boundedForced(modelName: String, options: OptimOptions, from: String?): InteractionModel =
        if (isBuilt(modelName)) builtBounded(modelName, options, from, "initModelBoundedForce") { _, open -> open() }
        else bounded(modelName, InitModelOptimized.force(modelName, options, say = { log(it.replaceFirst("initModelBounded:", "initModelBoundedForce:")) }, from = from, by = OptimCall.BOUNDED), "initModelBoundedForce")

    /** [opened], which is on ExecuTorch: anything else would have its weights in memory */
    private fun bounded(modelName: String, opened: Optimized, call: String = "initModelBounded"): InteractionModel =
        if (opened is Optimized.OnOnnxRuntime) throw notBounded(modelName, call, opened.reasons) else onExecuTorch(modelName, opened, call)

    private fun notBounded(modelName: String, call: String, reasons: List<String>) = IllegalStateException(
        "$call(\"$modelName\"): it can't be bounded, for it runs on ONNX Runtime, which keeps its weights in memory" +
            (if (reasons.isEmpty()) "" else ": " + reasons.joinToString("; ")) + ". initModel opens it there")

    private fun optimForced(modelName: String, options: OptimOptions, from: String?): InteractionModel = InitModelOptimized.force(modelName, options, say = { log(it.replaceFirst("initModelOptimized:", "initModelOptimizedForce:")) }, from = from).let { opened ->
        if (opened !is Optimized.OnOnnxRuntime) onExecuTorch(modelName, opened) else {
            log("initModelOptimizedForce: ${opened.source.name} runs on ONNX Runtime, not ExecuTorch: ${opened.reasons.joinToString("; ")}")
            forcedOpen(modelName)
        }
    }

    private fun onExecuTorch(modelName: String, opened: Optimized, call: String = "initModelOptimized"): InteractionModel {
        // A text model has said itself where it runs and why
        if (opened is Optimized.OnExecuTorch) cpuOnly(modelName, call)
        return when (opened) {
            is Optimized.OnExecuTorch -> opened.model
            is Optimized.TextOnExecuTorch -> OrtScopes.opened(opened.session, opened.new).also { ScriptRuns.opened("model:${it.id}") }
            is Optimized.OnOnnxRuntime -> throw IllegalArgumentException("${opened.source.name} runs on ONNX Runtime")
        }
    }

    private fun cpuOnly(modelName: String, call: String) {
        if (Engine.current.gpu) log("$call: ${modelName.trim()} runs on the CPU, --gpu or not: on ExecuTorch only text models run on the GPU, those of a Mac with Apple silicon. initModel runs an ONNX model on it")
    }

    /**
     * [what] (an imported model by its name, or a File: ONNX, a .pt2, a TorchScript .pt or a GGUF) converted by hand [to] convert.PT2 (an
     * ExportedProgram), PTE (ExecuTorch, with its weights in a .ptd beside it), MLPACKAGE (CoreML) or AOTI (an
     * AOTInductor package), with AmieConversion. Written to [output], a file or a folder, else kept in AMP/models/<type>/<name> (ptdPte, pt2, mlpackage, aoti), converted only when its source really changed; checked before it is
     * returned (it runs and must answer as its source does). initModelOptimized converts on its own: this is for the files
     */
    fun convertModel(
        what: String, to: vektor.convert, output: File? = null, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
    ): ConvertedModel = ModelConversions.convert(ModelChecks.nameOnly(what, "convertModel"), to, output, OptimOptions.of(inputShape, backend, dtype, sequenceLength)) { log("convertModel: $it") }
    /** The model file [what] converted as the other convertModel converts a name: convertModel(File("ok.onnx"), convert.PTE, output = File("out")) */
    fun convertModel(
        what: File, to: vektor.convert, output: File? = null, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
    ): ConvertedModel = ModelConversions.convert(pathOf(what), to, output, OptimOptions.of(inputShape, backend, dtype, sequenceLength)) { log("convertModel: $it") }
    /**
     * Whether AMP has a model of that name, built, a text model, a speech model or one imported into
     * AMP/models/<type>: if (!hasModel("x")) modelBuilder("x", data)
     */
    fun hasModel(modelName: String): Boolean = TextModels.has(modelName) || hasModule(modelName) || ImportedModels.has(modelName)
    /**
     * A model to ask and nothing more: a snapshot of the head it has now, which answers with .predict(text),
     * .scores(text), .run(text), .answer(text), .predictions(text). It trains nothing, changes nothing and can't be
     * closed from under anyone; it needs no session of the model, leaves one that is open alone and stays on its head
     * when the model is trained again. What asks for the same head shares one snapshot, and only the encoder is shared
     * with the sessions. It goes when the run ends, or earlier with .close(); `val m by sessionMod("name")` works too
     */
    fun sessionMod(modelName: String): SessionMod = ScriptRuns.keep(SharedModels.take(modelName))
    /**
     * The same for one block, in which the model's functions are at hand: sessionMod("name") { predict("text") }.
     * It goes when the block ends; returns the block's value
     */
    fun <T> sessionMod(modelName: String, block: SessionMod.() -> T): T = sessionMod(modelName).use(block)
    /** sessionMod under the name it had before: a saved script still runs, and the console says the new name */
    @Deprecated("sharedModel is sessionMod now", ReplaceWith("sessionMod(modelName)"))
    fun sharedModel(modelName: String): SessionMod {
        log("sharedModel is called sessionMod now; this script still runs, write sessionMod(\"$modelName\") when you next edit it")
        return sessionMod(modelName)
    }
    @Deprecated("sharedModel is sessionMod now", ReplaceWith("sessionMod(modelName, block)"))
    fun <T> sharedModel(modelName: String, block: SessionMod.() -> T): T {
        log("sharedModel is called sessionMod now; this script still runs, write sessionMod(\"$modelName\") { } when you next edit it")
        return sessionMod(modelName, block)
    }
    /**
     * Package jar sessions: packages.available(), packages.fetch("x.jar"), packages.print(), packages.closeAll();
     * packages.meta("x.jar") what the jar says it needs, packages.test("x.jar") runs the tests it declares
     */
    val packages: JarPackages get() = JarPackages
    /**
     * The swarm of a model group of the env (the one open on it, else opened now): the models asked together.
     * .predict(text) is the label with the best score across them, .scores(text) each label's best score,
     * .each(text) every model's own label, .vote(text) the label most models give, .ask(text) every raw answer
     */
    fun group(name: String): ModelSwarm = ModelGroups.acquire(name).let { (swarm, opened) -> OrtScopes.opened(swarm, opened) }.also { ScriptRuns.opened("group:${it.id}") }
    /**
     * The models of a merged graph run one after another on the set [params] of its record's debugParams, as `vektor group debug
     * --paramsFrom one --on dummy-chain` does: what went into and out of each, and whether the merged graph gives the same. Its files
     * are first held against the SHA-256 in the record; one that changed is an IllegalStateException.
     * debug(params = "one", groupedGraph = "dummy-chain")
     */
    fun debug(params: String, groupedGraph: String): vektor.GraphDebug = MergedGraphs.only(groupedGraph)
        .let { MergeDebug.debug(it, params) }
    /** The same for a merged .onnx file with its record beside it */
    fun debug(params: String, groupedGraph: File): vektor.GraphDebug = debug(params, groupedGraph.path)
    /**
     * The model groups of the envs: groups.print(), groups.names(), groups.create("name", listOf("a", "b")),
     * groups.add("name", "model"), groups.remove("name", "model"), groups.delete("name"), groups.closeAll()
     */
    val groups: ModelGroups get() = ModelGroups
    /**
     * A model of the Hugging Face Hub as AMP/models/<type>/<name>, by its repo id (owner/name) or its huggingface.co
     * address; returns the name, so initModel(importFromHuggingFace("owner/repo")) opens it. The first call downloads what the
     * Models page would pick, a plain model.onnx when there is one, with the config and tokenizer files beside it; once
     * the folder is there a call asks nothing of the network. [name] is the folder's name, blank for the repo's last
     * part. A private or gated repo needs HF_TOKEN in the app's environment. A repo that can't be read, has nothing
     * that runs here or doesn't fit on the disk is refused with the reason in the message
     */
    fun importFromHuggingFace(repo: String, name: String = ""): String = HfImports.ensure(repo, name, say = { log(it) })
    /**
     * The models a JSON file describes, each imported as the other importFromHuggingFace does: {"models": [{"repo": "owner/name",
     * "name": "mine"}, "owner/other"]}. Returns their names in the file's order; those that can't be had are named in the
     * exception, once the rest are in
     */
    fun importFromHuggingFace(models: File): List<String> = HfImports.ensureAll(models, say = { log(it) })
    /**
     * The Hub searched for models initModel opens: huggingFace.search("bert", format = "onnx") the repo ids, the most
     * downloaded first, each printed with its task, downloads and formats; format is onnx, torchscript, tensorflow,
     * tflite or all. An id goes on to importFromHuggingFace("…")
     */
    val huggingFace: HuggingFaceScript get() = HuggingFaceScript { log(it) }
    /**
     * Saved states on this machine, `AMP/states/<name>.json`: any JSON text under a name matching
     * [A-Za-z0-9._-]{1,64}. A failure is one ERROR line, never an exception
     */
    fun saveState(name: String, json: String) {
        runCatching { ScriptStates.save(name, json) }
            .onSuccess { log("saveState: '$name' stored (${json.length} chars)") }
            .onFailure { log("saveState: '$name' not stored: ${it.message}", LogLevel.ERROR) }
    }
    fun loadState(name: String): String? =
        runCatching { ScriptStates.load(name) }
            .onSuccess { log(if (it == null) "loadState: no state '$name'" else "loadState: '$name' read (${it.length} chars)") }
            .onFailure { log("loadState: '$name' not read: ${it.message}", LogLevel.ERROR) }
            .getOrNull()
    fun listStates(): List<String> =
        runCatching { ScriptStates.names() }
            .onSuccess { log("listStates: ${it.size} saved state(s)" + (if (it.isEmpty()) "" else ": " + it.joinToString(", "))) }
            .onFailure { log("listStates: not read: ${it.message}", LogLevel.ERROR) }
            .getOrDefault(emptyList())

    /**
     * Default no-op implementations for optional script actions
     * A fixed ONNX model with initModel's interface (inference, getStatus, close); its session is managed by OrtSessions
     */
    fun importModelOnnx(file: File): InteractionModel? = runCatching { openOnnxModel(Path.of(pathOf(file))) }.getOrNull()?.let { model ->
        OrtSessions.find("onnx:${model.name}").lastOrNull()?.let { session -> ScriptRuns.opened("ort:${session.id}") }
        OrtScopes.opened(model, "ONNX ${model.name}") { model.ortSession }
    }
    /**
     * Any model file or folder, with initModel's interface: an .onnx file, a TorchScript file (.pt, .pth, .torchscript), a
     * TensorFlow SavedModel folder (saved_model.pb and variables/), or a folder holding one, such as a Hugging Face repo
     * with onnx/model.onnx. It takes text when a tokenizer.json is next to it or a folder up, answers the labels of its
     * config.json, and takes tensors: .inputs and .outputs say what, .run(floatArrayOf(…)), .run(longArrayOf(…)) and
     * .run(mapOf("name" to values)) run it. PyTorch's and TensorFlow's natives are downloaded on their first use on a
     * machine, which the console says. A new model every call, closed with the block around it, listed on the
     * Sessions tab with Terminate. Never throws: what can't be opened (TFLite, a frozen graph, weights alone, no
     * natives for this machine) is one error line with what would work, and null
     */
    fun importModel(file: File): InteractionModel? = runCatching { ImportedModels.held(ImportedModels.open(path = ImportedModels.expand(file.path))) }
        .onFailure { log("importModel: ${it.message ?: it.cause?.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }
        .getOrNull()
    /** What convertModel converts to, for a script, where `vektor` is this API and not the package: convert.PTE */
    val convert: ConvertTargets get() = ConvertTargets
    /** Global ORT sessions: sessions.print(), sessions.cancel("name"), sessions.cancelAll() */
    val sessions: OrtSessions get() = OrtSessions
    /** Closes every session open of the model [what], or the one of a `#id` or a name, or all for `all`; how many closed: terminate("sst2"). A model that is answering goes on and stays open: an IllegalStateException says so */
    fun terminate(what: String): Int = org.vektor.api.VInterp.terminate(what)
    /** Internal reader of every open ORT session: inputs, outputs, runs and whether it is busy */
    fun ortSessions(): List<String> = OrtSessions.print()
    /**
     * What the block opens is for that block alone: closed when it ends, however it ends, the last opened first, so a
     * handle kept past it fails as closed. A session open before the block is used and left open. Returns the block's value,
     * by delegation too: val label by ortClosable("one") { initModel("sst2").predict(text) }
     */
    fun <T> ortClosable(name: String = "closable", block: () -> T): T = OrtScopes.closable(name, block)
    /** val label by ortClosable("one").lazy { initModel("sst2").predict(text) }: the block runs at the first use of label */
    fun ortClosable(name: String = "closable"): OrtLater = OrtLater(object : OrtLater.Scope { override fun <T> run(block: () -> T): T = ortClosable(name, block) })
    /**
     * Runs the block without the console line each model answer writes, for asking a model thousands of times to
     * measure it; the script's own log lines show as always. Returns the block's value
     */
    fun <T> quietly(block: () -> T): T = org.example.project.components.terminal.window.controller.runtime.AnswersQuiet.during(block)
    /**
     * ortClosable run in the background: the block runs on a thread of its own and the call returns a job at once.
     * What the block opens is closed when it ends, however it ends, and a template started in it ends with it. The job
     * ends with the script, however that ends, and with an ortClosable block around the call: .await() is the block's
     * value and rethrows its failure, .await(millis) waits that long at most (null if it hasn't ended), .done, .state, .cancel()
     */
    fun <T> ortAsync(name: String = OrtJobs.DEFAULT_NAME, block: () -> T): OrtJob<T> = OrtJobs.start(name, block)
    /**
     * What the block opens stays open across runs until it is terminated or freed, and a session open before the block
     * is kept too, also from a closable around it. Returns the block's value, by delegation too, open at that line:
     * val model by ortStatic("sentiment") { initModel("sst2") }
     */
    fun <T> ortStatic(name: String = "static", block: () -> T): T = OrtScopes.static(name, block)
    /** ortStatic of a block that gives a model, which `val model by ortStatic(…) { initModel("sst2") }` takes too. The name's type is only what lets the compiler tell the two apart by what the block gives */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortStatic(name: CharSequence, block: () -> M): M = OrtScopes.static(name.toString(), block)
    /** val model by ortStatic("sentiment").lazy { initModel("sst2") }: nothing opens until the first use of model */
    fun ortStatic(name: String = "static"): OrtLater = OrtLater(object : OrtLater.Scope { override fun <T> run(block: () -> T): T = ortStatic(name, block) })
    /**
     * Kept like ortStatic while an open model outside the required scopes needs what it holds, such as a group over a
     * model opened in the block; any other session open beside it, a package say, neither keeps nor frees it. Once no
     * model needs it, what it holds is freed, and the block opens it again when next run. A model asked after what it
     * needs was freed or terminated fails with an error that names what is missing and why. Returns the block's value
     */
    fun <T> ortRequired(name: String = "required", block: () -> T): T = OrtScopes.required(name, block)
    /** ortRequired of a block that gives a model, which `val model by ortRequired(…) { initModel("sst2") }` takes too. The name's type is only what lets the compiler tell the two apart by what the block gives */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortRequired(name: CharSequence, block: () -> M): M = OrtScopes.required(name.toString(), block)
    /** ortRequired by delegation, its block run at the first use: val model by ortRequired("shared").lazy { … } */
    fun ortRequired(name: String = "required"): OrtLater = OrtLater(object : OrtLater.Scope { override fun <T> run(block: () -> T): T = ortRequired(name, block) })
    /**
     * Kept like ortStatic, at most max sessions under the name: when one more is opened the oldest is closed first.
     * Returns the block's value
     */
    fun <T> ortLimited(name: String, max: Int, block: () -> T): T = OrtScopes.limited(name, max, block)
    /** ortLimited of a block that gives a model, which `val model by ortLimited(…) { initModel("sst2") }` takes too. The name's type is only what lets the compiler tell the two apart by what the block gives */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortLimited(name: CharSequence, max: Int, block: () -> M): M = OrtScopes.limited(name.toString(), max, block)
    /** ortLimited by delegation, its block run at the first use: val model by ortLimited("three", 3).lazy { … } */
    fun ortLimited(name: String, max: Int): OrtLater = OrtLater(object : OrtLater.Scope { override fun <T> run(block: () -> T): T = ortLimited(name, max, block) })
    /**
     * Kept like ortStatic while what the name holds takes [max] of memory at most, "4 GB" or "512 MB": when it takes more, the one
     * asked for longest ago is closed. Counted is what each model took when it was loaded, its weights at least, a shared encoder once; the new one is
     * open before the old one closes, so for a moment both are there. One bigger than [max] is kept alone, and the console says so
     */
    fun <T> ortBounded(name: String, max: String, block: () -> T): T = OrtScopes.bounded(name, max, block)
    /** ortBounded of a block that gives a model, as the other ortLimited is ortLimited's */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortBounded(name: CharSequence, max: String, block: () -> M): M = OrtScopes.bounded(name.toString(), max, block)
    /** ortBounded by delegation, its block run at the first use: val model by ortBounded("models", "4 GB").lazy { … } */
    fun ortBounded(name: String, max: String): OrtLater = OrtLater(object : OrtLater.Scope { override fun <T> run(block: () -> T): T = ortBounded(name, max, block) })
    /** ortStatic under the name it had before: a saved script still runs, and the console says the new name */
    @Deprecated("ortForever is ortStatic now", ReplaceWith("ortStatic(name, block)"))
    fun <T> ortForever(name: String = "static", block: () -> T): T {
        log("ortForever is called ortStatic now; this script still runs, write val m by ortStatic(\"$name\") { } when you next edit it")
        return ortStatic(name, block)
    }
    /**
     * What the static, timed and limited blocks keep: ortScopes.print(), ortScopes.free("name"), ortScopes.freeAll()
     */
    val ortScopes: vektor.ortScopes get() = vektor.ortScopes
    /**
     * Runs the block and returns its value; when it throws, handler's value for what it threw instead, and the run goes
     * on. A stop, a cancel and an Error such as OutOfMemoryError are never handled: they go on as they would
     */
    fun <T> handleBy(handler: (Throwable) -> T, block: () -> T): T = ScriptStops.handleBy(handler, block)
    /**
     * What the local text model (AMP/models/text) makes of an error: what is wrong and how to fix it, from [message],
     * main.kts and the env, printed and returned. It only answers: the script stays as it is. Without a text model, or
     * short of RAM to open one, an ERROR line says why and the answer is ""
     */
    fun handleBy(message: String): String = handleBy(listOf(message))
    /**
     * The same for error lines, as errorLog() gives them: the last ten go to the model, with main.kts and the env.
     * With no lines it says so and asks nothing
     */
    fun handleBy(lines: List<String>): String {
        if (lines.isEmpty()) {
            log("handleBy: the error terminal is empty, nothing to ask about")
            return ""
        }
        val model = ErrorHelp.model() ?: run {
            log("handleBy: no text model in AMP/models/text to ask; add one, such as Qwen 2.5 1.5B as an ONNX Runtime GenAI export", LogLevel.ERROR)
            return ""
        }
        log(if (ErrorHelp.isOpen(model)) "handleBy: asking $model" else "handleBy: opening $model to ask it; the first answer takes longer", LogLevel.INTERNAL)
        val answer = try { ErrorHelp.ask(model, lines) } catch (e: NotOpened) {
            log("handleBy: ${e.message}", LogLevel.ERROR)
            return ""
        }
        log(answer)
        return answer
    }
    /** The error terminal's last lines handed to the local text model: handleBy() after a command or a run failed, and the console says why */
    fun handleBy(): String = handleBy(errorLog())
    /**
     * The error terminal's log: the last error lines the console showed, oldest first, as the console has them: a
     * run's failures, what a command printed on stderr and why it failed, the app's own error lines. Emptied with the
     * console, which a run does when it starts, so they are the run's. handleBy() hands them to the local text model
     */
    fun errorLog(last: Int = 20): List<String> = ErrorTerminal.lines(last)
    /** The same for what was thrown, by its type, message and line: handleBy({ e -> handleBy(e) }) { … } asks about what the block threw */
    fun handleBy(error: Throwable): String = handleBy(ErrorHelp.describe(error))
    /** importModel under the name it had for TensorFlow alone: a saved script still runs, and the console says the new name */
    @Deprecated("importModelTensorflow is importModel now", ReplaceWith("importModel(it)"))
    fun importModelTensorflow(it: Path): InteractionModel? {
        log("importModelTensorflow is importModel now, which opens TensorFlow, PyTorch and ONNX alike; this script still runs, write importModel(...) when you next edit it")
        return importModel(it.toFile())
    }
    /**
     * Runs text through the context model; tokens receives the input ids, returns last_hidden_state [batch][token][hidden]
     */
    fun forwardContext(text: String, tokens: (matrix: LongArray) -> Unit = {}): Array<Array<FloatArray>>? = null
    fun validateMetrics(modelPath: Path, train: Path, test: Path) {}
    /**
     * Reads the last stored validation of AMP/models/intents/<modelName> and prints it; labels narrows the table to those labels
     */
    fun validateMetrics(modelName: String, labels: List<String> = emptyList()): MetricsReport =
        MetricsReport.load(modelName).asked().print(labels)
    /** ASCII bar chart of the stored validation: accuracy, macro F1 and the F1 of each label (or the given ones) */
    fun metricsChart(modelName: String, labels: List<String> = emptyList()): MetricsReport =
        MetricsReport.load(modelName).asked().chart(labels)
    /** ASCII line chart of accuracy and macro F1 across every build of the model */
    fun metricsHistory(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().history()
    /** The last validation's confusion matrix as an ASCII grid */
    fun confusionMatrix(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().confusion()
    /** The validation rows the last run got wrong, the surest first (their texts only when the model keeps texts) */
    fun mistakes(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().mistakes()
    /**
     * The training rows whose label the heads that didn't see them doubt; a build with buildOptions(folds = 5) finds them
     */
    fun suspects(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().suspects()
    /**
     * How far the scores can be trusted: how often each score bin was right, the calibration error, what a score gate keeps
     */
    fun calibrationChart(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().calibration()
    /** Loss and accuracy by epoch of the chosen head of the last build, or of the last fine-tune */
    fun trainingCurves(modelName: String): MetricsReport = MetricsReport.load(modelName).asked().curves()
    fun implementation(it: BuildSettings) {}
    fun import(it: SettingsEnv) {}
    /**
     * Gradle-style dependency, "group:module:version" or a jar file name; literal calls are sourced before the script compiles
     */
    fun import(notation: String) { ScriptEnvironments.current?.import(notation) ?: logInternal("import: no environment is active", LogLevel.ERROR) }
    fun implementation(notation: String) = import(notation)
    /** Prints the env being sourced, what this run sourced and everything in the environment; returns its packages */
    fun internalEnv(): List<String> =
        ScriptEnvironments.current?.print() ?: emptyList<String>().also { logInternal("internalEnv: no environment is active", LogLevel.ERROR) }
    /**
     * Rows of the file keyed by row index (header excluded) with their count; a named column keeps only that cell per row
     */
    fun sourceFile(file: File, column: String = ""): Pair<Int, Map<Int, List<String>>> = readSourceFile(file.path, column)
    /** Labeled data file with its text/label columns inferred: val train = readFile(File("train.csv")) */
    fun readFile(file: File): DataSource? = DataSource.read(file.path)
    /**
     * The labeled texts [name] that people share in github.com/samging/VektorData, its test rows related to it:
     * modelBuilder("house-commands", dataset("house-commands")). Downloaded once into AMP/datasets and read from there after;
     * [update] downloads it as it is now. The console says who made it and its license. A name that isn't there is an
     * IllegalArgumentException that says which are, and GitHub out of reach an IOException
     */
    fun dataset(name: String, update: Boolean = false): DataSource = Datasets.open(name, update)
    /** Logs the file as pandas' df.info() lays it out: `logInfo(readFile(File("x.csv")))`, the same as `log(source("x.csv"))` */
    fun logInfo(source: DataSource?) = log(source.info(), if (source == null) LogLevel.ERROR else LogLevel.INFO)
    /** Gives the model a test file to validate on after training on train: relate(train, File("test.csv")) */
    fun relate(train: DataSource?, test: File): DataSource? = train?.relate(test)
        ?: null.also { logInternal("relate: no training source to relate $test to", LogLevel.ERROR) }
    fun modelBuilder(modelName: String, data: DataSource?): ModelCreationalInterface = modelBuilder(modelName, BuildOptions()) { data ?: emptyList<String>() }
    /** The same build with its own options: which heads to try, how to pick, whether to preprocess, the split */
    fun modelBuilder(modelName: String, data: DataSource?, options: BuildOptions): ModelCreationalInterface = modelBuilder(modelName, options) { data ?: emptyList<String>() }
    fun importPlugin(plugin: String) {}
    fun modelBuilder(modelName: String, it: (Any) -> Any): ModelCreationalInterface = modelBuilder(modelName, BuildOptions(), it)
    fun modelBuilder(modelName: String, options: BuildOptions, it: (Any) -> Any): ModelCreationalInterface = object : ModelCreationalInterface() {}
    /**
     * One head to try: hidden layer widths (none = linear), epochs, batch size, learning rate, Relu or Tanh; then what
     * keeps it from memorising (weight decay, dropout, label smoothing), how the rate moves (constant, cosine, linear,
     * with a warm-up) and early stopping (patience); all off unless given, so a plain head trains as it always has
     */
    fun architecture(hidden: List<Int> = listOf(16), epochs: Int = 150, batchSize: Int = 16, learningRate: Double = 0.01, activation: String = "Relu", weightDecay: Double = 0.0, dropout: Double = 0.0, labelSmoothing: Double = 0.0, schedule: String = "constant", warmupEpochs: Int = 0, patience: Int = 0, name: String? = null): Architecture =
        Architecture(hidden, epochs, batchSize, learningRate, activation, weightDecay, dropout, labelSmoothing, schedule, warmupEpochs, patience, name)
    /**
     * How a build goes: the heads to compare (the four defaults unless given), macroF1 or accuracy to pick by, preprocessing on or off, the validation share;
     * folds cross-validates every head (and finds rows that look mislabeled), calibrate makes the scores honest, cacheEmbeddings keeps the vectors on disk
     */
    fun buildOptions(candidates: List<Architecture> = Architecture.DEFAULT_CANDIDATES, pickBy: String = "macroF1", preprocess: Boolean = true, validationFraction: Double = 0.2, seed: Int = 42, balanceClasses: Boolean = false, keepTexts: Boolean = true, folds: Int = 0, calibrate: Boolean = false, cacheEmbeddings: Boolean = true, keepMistakes: Int = 25): BuildOptions =
        BuildOptions(candidates, pickBy, preprocess, validationFraction, seed, balanceClasses, keepTexts, folds, calibrate, cacheEmbeddings, keepMistakes)
    /**
     * Heads for buildOptions(candidates = ...) from every combination of the values given, or trials of them drawn at random
     */
    fun searchSpace(hidden: List<List<Int>> = SEARCH_HIDDEN, learningRates: List<Double> = SEARCH_RATES, epochs: List<Int> = listOf(150), batchSizes: List<Int> = listOf(16), activations: List<String> = listOf("Relu"), dropouts: List<Double> = listOf(0.0), weightDecays: List<Double> = listOf(0.0), patience: Int = 0, trials: Int = 0, seed: Int = 42): List<Architecture> =
        searchHeads(hidden, learningRates, epochs, batchSizes, activations, dropouts, weightDecays, patience, trials, seed)

    /**
     * Teaches a trained model more without starting over: rows of labels it knows correct and sharpen it, a label it
     * doesn't know is added to its head, and its earlier data is replayed so it keeps what it knew. The data is what
     * modelBuilder takes (readFile(File("more.csv")), listOf("text" to "label"), mapOf("label" to texts)). The model before
     * stays in AMP/models/intents/<name>/versions: versions(name) lists them, rollback(name, n) brings one back
     */
    fun fineTune(modelName: String, data: Any?, options: FineTuneOptions = FineTuneOptions()): ModelCreationalInterface {
        val source = data as? DataSource
        val file = runCatching {
            fineTuneClassifier(modelName, parseLabeledData(data), dataName = source?.name, options = options,
                validation = source?.related?.samples(), validationName = source?.related?.name)
        }.onFailure { log("fineTune: '$modelName' was not fine-tuned: ${it.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }.getOrNull()
        if (file != null) log("fineTune: '$modelName' saved, initModel(\"$modelName\") answers with it")
        return object : ModelCreationalInterface() {
            override val modelName: String? = if (file != null) modelName else null
        }
    }
    /**
     * How a fine-tune goes: epochs and rate (lower than a build's), how near the head stays to where it was (stayNear),
     * whether the earlier data is replayed and how much of it, how many first layers keep their weights (freeze)
     */
    fun fineTuneOptions(epochs: Int = 40, learningRate: Double = 0.002, batchSize: Int = 16, stayNear: Double = 0.01, replay: Boolean = true, replayPerLabel: Int = 200, freeze: Int = 0, balanceClasses: Boolean = true, validationFraction: Double = 0.2, seed: Int = 42, preprocess: Boolean = true, patience: Int = 0, calibrate: Boolean = false, cacheEmbeddings: Boolean = true, keepMistakes: Int = 25, minNewLabelRows: Int = 3): FineTuneOptions =
        FineTuneOptions(epochs, learningRate, batchSize, stayNear, replay, replayPerLabel, freeze, balanceClasses, validationFraction, seed, preprocess, patience, calibrate, cacheEmbeddings, keepMistakes, minNewLabelRows)
    /**
     * Fits a temperature on labeled rows the model hasn't seen, so a score of 0.8 is right about 80% of the time; the
     * answers stay the same. A new version, like a fine-tune
     */
    fun calibrate(modelName: String, data: Any?): ModelCreationalInterface {
        val source = data as? DataSource
        val file = runCatching { calibrateClassifier(modelName, parseLabeledData(data), dataName = source?.name) }
            .onFailure { log("calibrate: '$modelName' was not calibrated: ${it.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }.getOrNull()
        return object : ModelCreationalInterface() {
            override val modelName: String? = if (file != null) modelName else null
        }
    }
    /** The model's versions, the current one first, then the earlier heads kept in versions/ (the ten newest) */
    fun versions(modelName: String): List<ModelVersions.Version> {
        val all = ModelVersions.list(modelName)
        if (all.isEmpty()) log("versions: there is no model '$modelName'", LogLevel.ERROR)
        // A rollback's note repeats what its line says; a fine-tune's says what it was fine-tuned on
        else logInternal((listOf("versions '$modelName' · ${all.size} kept") +
            all.map { it.describe() + (it.note?.takeIf { _ -> it.kind != "rollback" }?.let { n -> " · $n" } ?: "") }).joinToString("\n"))
        return all
    }
    /** Makes an earlier version the model again, as a new version (so a rollback can be undone); true when it did */
    fun rollback(modelName: String, version: Int): Boolean =
        runCatching { ModelVersions.rollback(modelName, version) }
            .onSuccess { log("rollback: '$modelName' answers with the head of v$version again") }
            .onFailure { log("rollback: ${it.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }
            .isSuccess
    /**
     * The texts the model is least sure about, from a csv's text column or a text file's lines (else what it was asked
     * over HTTP), written with its guess to AMP/<modelName>-to-label.csv: fill in the labels and fineTune on the file.
     * diverse picks texts unlike each other among its closest calls, so a few labels cover more kinds of text
     */
    fun textsToLabel(modelName: String, file: File? = null, limit: Int = 50, diverse: Boolean = false): File? {
        val from = if (file == null) null else DataSource.locate(file.path) ?: run {
            log("textsToLabel: ${file.path} not found", LogLevel.ERROR)
            return null
        }
        return runCatching { writeTextsToLabel(modelName, from, limit, strategy = if (diverse) PickStrategy.DIVERSE else PickStrategy.CLOSEST) }
            .onFailure { log("textsToLabel: ${it.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }
            .getOrNull()
    }
    /**
     * A text the model answers wrongly, with the label it should give: written labeled at the top of its queue
     * (AMP/<modelName>-to-label.csv), as the Models page's correction chips do, so the next fineTune on the queue learns
     * it; the label in the model's spelling, a text the queue has relabeled. Returns the queue's file, null when it isn't
     * written (a model that keeps no texts has no queue; the console says why, never with the text)
     */
    fun teach(modelName: String, text: String, label: String): File? = writeCorrection(modelName, text, label)
    /**
     * The rows of the model's queue in the file's order, labeled or not, each with what the model answered when it got
     * there or was graded last; printed as a table (an internal line). None for a model that keeps no texts
     */
    fun queue(modelName: String): List<LabelQueue.Row> {
        if (!moduleExists(modelName)) return emptyList<LabelQueue.Row>().also { log("queue: there is no model '$modelName'", LogLevel.ERROR) }
        val manifest = runCatching { readModule(modelName)?.second }.getOrNull() ?: return emptyList<LabelQueue.Row>().also { log("queue: '$modelName' can't be read", LogLevel.ERROR) }
        if (!manifest.keepTexts) return emptyList<LabelQueue.Row>().also { log("queue: '$modelName' answers other people and keeps no texts, so it has no queue", LogLevel.ERROR) }
        val file = LabelQueue.fileFor(modelName)
        return LabelQueue.rows(file).also { logInternal(queueLines(modelName, file.name, it).joinToString("\n")) }
    }
    /**
     * What a fine-tune on the data would do, worked out without training, in the words of the Models page's plan strip
     * (an internal line): the rows, the labels they are and add, the earlier rows replayed, what is dropped, what is
     * worth a second look and what keeps it from starting (an ERROR line then). The data is what fineTune takes; without
     * it, the labeled rows of the model's queue. Nothing is trained or written: .ok says whether fineTune would start
     */
    fun planFineTune(modelName: String, data: Any? = null, options: FineTuneOptions = FineTuneOptions()): FineTunePlan {
        val queue = LabelQueue.fileFor(modelName)
        val samples = if (data != null) parseLabeledData(data) else DataSource.quietSamples(queue).orEmpty()
        val on = when (data) {
            null -> "the labeled rows of its queue"
            is DataSource -> data.name
            else -> "rows from the script"
        }
        val plan = workOutFineTune(modelName, samples, options).let { plan ->
            // A queue with nothing labeled isn't a file without columns: say what it lacks
            if (data != null || samples.isNotEmpty() || !moduleExists(modelName)) plan
            else plan.copy(problems = listOf(
                if (readModule(modelName)?.second?.keepTexts == false) "it keeps no texts, so it has no queue; give planFineTune the rows to plan on"
                else "nothing in its queue (${queue.name}) is labeled yet; teach puts labeled rows there"
            ))
        }
        logInternal(planLines(plan, on).joinToString("\n"))
        planBlocks(plan).firstOrNull()?.let { log("planFineTune: a fine-tune of '$modelName' on $on would not start: $it", LogLevel.ERROR) }
        return plan
    }
    /**
     * What the model answers now to every text of its queue, as the Models page grades it after its head changed (a
     * fineTune, rollback or calibrate): each row's guess, score and runner-up written again, the labels kept. Returns
     * the rows graded, none when it has no queue; the console says how many labeled texts it answers right
     */
    fun regradeQueue(modelName: String): List<LabelQueue.Row> {
        if (LabelQueue.rows(LabelQueue.fileFor(modelName)).isEmpty()) return emptyList<LabelQueue.Row>().also { logInternal("regradeQueue: '$modelName' has no texts in a queue to grade") }
        return runCatching { gradeQueueAgain(modelName) }
            .onFailure { log("regradeQueue: ${it.message ?: it.javaClass.simpleName}", LogLevel.ERROR) }
            .getOrNull()?.let { LabelQueue.rows(it) }.orEmpty()
    }
    /** Sentence vectors kept on disk so a text is embedded once: embeddingCache.print(), embeddingCache.clear() */
    val embeddingCache: EmbeddingCache get() = EmbeddingCache
    /**
     * The preprocessor alone, without training: prints what it would clean, drop and refuse; true when a build could start
     */
    fun checkData(data: Any?): Boolean {
        val samples = org.example.project.components.terminal.window.controller.jetbrainDLBuilder.parseLabeledData(data)
        val result = org.example.project.components.terminal.window.controller.jetbrainDLBuilder.Preprocessor.run(samples)
        result.lines().forEach { log("checkData: $it", if (it.startsWith("error:")) LogLevel.ERROR else LogLevel.DATA) }
        log(if (result.ok) "checkData: a build can start on these ${result.samples.size} rows" else "checkData: a build would stop; fix the ${result.errors.size} ${if (result.errors.size == 1) "reason" else "reasons"} above", if (result.ok) LogLevel.INFO else LogLevel.ERROR)
        return result.ok
    }

    /**
     * Runs a command through the person's login shell ($SHELL -lc, so their PATH and tools work; /bin/sh -c without
     * SHELL, cmd /c on Windows) and waits for it. The console shows the command, then what it prints as it comes:
     * both at the internal level, stderr as error lines. A non-zero exit is no exception: .ok, .exit, .out, .err, .lines.
     * dir is where it runs (the home folder unless given; ~/ works); after timeoutSeconds it is stopped with all it
     * started, 0 means no limit; env is added to its environment
     */
    fun shell(command: String, dir: File? = null, timeoutSeconds: Int = 120, env: Map<String, String> = emptyMap()): ShellResult =
        ShellCommands.shell(command, dir?.path, timeoutSeconds, env, this::log)
    /**
     * Exports a script as a bundle that runs without the app, as Export… over the editor does. [script] is main.kts, a
     * template's name or id, or a File; [to] a new or empty folder (~/ works), the first free one under ~/vektor-bundles
     * when none is given. What can't be included stops it unless [anyway], which writes it and says so in its README;
     * [planOnly] only says what would go in; [compiled] false carries the text and the Kotlin compiler instead of classes.
     * The console says what goes in and where it went. Returns the bundle's folder, null when nothing was written
     */
    fun exportJvm(script: String = "main.kts", to: File? = null, anyway: Boolean = false, planOnly: Boolean = false, compiled: Boolean = true): File? = exported(script, to, anyway, planOnly, compiled)
    /** The script file [script] exported as the other exportJvm exports a name */
    fun exportJvm(script: File, to: File? = null, anyway: Boolean = false, planOnly: Boolean = false, compiled: Boolean = true): File? = exported(pathOf(script), to, anyway, planOnly, compiled)

    private fun exported(script: String, to: File?, anyway: Boolean, planOnly: Boolean, compiled: Boolean): File? {
        fun problem(text: String): File? = null.also { log("exportJvm: $text", LogLevel.ERROR) }
        val found = ExportCommand.find(script.trim()) ?: return problem("no script '$script': not main.kts, a template's name or id, or a file")
        val mode = if (compiled) ExportMode.COMPILED else ExportMode.SCRIPT
        val plan = ScriptExporter.plan(found.code, found.name, found.source, ExportOptions(allowMissing = anyway, mode = mode))
        log("exportJvm: ${found.name} (${found.source}), ${mode.name.lowercase()}: ${plan.copies.size + plan.generated.size} files, ${plan.bytes shr 20} MB" +
            plan.manifest.models.takeIf { it.isNotEmpty() }?.joinToString(", ", ", models ") { it.name }.orEmpty() +
            plan.manifest.packages.takeIf { it.isNotEmpty() }?.joinToString(", ", ", packages ").orEmpty())
        plan.problems.forEach { log("exportJvm: can't include $it", LogLevel.ERROR) }
        if (planOnly) return null
        if (plan.problems.isNotEmpty() && !anyway) return problem("nothing written; deal with the above, or pass anyway = true")
        val out = to?.let { ImportedModels.expand(it.path) } ?: ScriptExporter.freeFolder(found.name)
        if (out.exists() && !(out.isDirectory && out.list().isNullOrEmpty())) return problem("$out isn't empty: a bundle goes in a new or empty folder")
        return runCatching { ScriptExporter.write(plan, out) }.fold(
            onSuccess = { written ->
                val bytes = written.treeFiles().sumOf { it.length() }
                log("exportJvm: written to ${written.path} (${bytes shr 20} MB); run it with: ${ScriptExporter.javaLine(written)}")
                written
            },
            onFailure = { problem(if (it is ExportFailed) "nothing written; the script doesn't compile:\n" + it.problems.joinToString("\n") else it.message ?: it.javaClass.simpleName) },
        )
    }

    /**
     * A script file (~/ works), what shell gives back. The arguments go to it one by one and are never joined into a
     * command line, so spaces and quotes arrive as they are. Run directly when it is executable, through the shell otherwise
     */
    fun shellScript(file: File, args: List<String> = emptyList(), dir: File? = null, timeoutSeconds: Int = 120, env: Map<String, String> = emptyMap()): ShellResult =
        ShellCommands.script(file.path, args, dir?.path, timeoutSeconds, env, this::log)

    /**
     * Serves the exported model over HTTP as the Models page's Listen does; null parameters keep what serving.json
     * says (host 127.0.0.1, port 8765, path /models/<name>, POST and GET, no min score). Under minScore it abstains,
     * answering fallbackLabel or no label. Returns the predict URL, null when it could not start (the console says
     * why: the model can't load, the port is taken, the path is served already)
     */
    fun serve(
        modelName: String, port: Int? = null, host: String? = null, path: String? = null, methods: List<String>? = null,
        minScore: Double? = null, fallbackLabel: String? = null,
    ): String? {
        val settings = runCatching { readServing(modelName).with(port, host, path, methods, minScore, fallbackLabel) }.getOrElse {
            log("serve: ${it.message}", LogLevel.ERROR)
            return null
        }
        return if (ModelServer.start(modelName, settings)) settings.url(modelName).also { log("serve: '$modelName' answers ${settings.methods.joinToString("/")} at $it") }
        else null.also { log("serve: '$modelName' could not start; the console has the reason", LogLevel.ERROR) }
    }
    /**
     * One local address for whichever model answers now, so what an application calls stays the same when the model
     * changes: val a = adapter("vision", "resnet-18"); a.url takes POST {"text"}, {"image": base64}, {"audio": base64},
     * {"inputs"} or a file's bytes, and gives the model what it takes, encoded its way. a.use("yolov10n") puts another
     * model behind it while it answers: requests running end on the model before, none is refused, and one that doesn't
     * open leaves the old answering. keep = true leaves the model before in memory to go back to at once; a.use(model)
     * takes one the script has open. [optim] opens it as initModelOptimized does; [path] is where it answers, such as the path a serve() had;
     * [fields] are the application's own names, mapOf("review" to "text"). `vektor adapter use vision yolov10n` changes it
     * from another terminal. An adapter of that name already open changes to [modelName]. a.close() stops it
     */
    fun adapter(name: String, modelName: String, port: Int? = null, optim: Boolean = false, path: String? = null, fields: Map<String, String> = emptyMap()): Adapter =
        adapterOf(name, ModelChecks.nameOnly(modelName, "adapter"), port, optim, path, fields)
    /** The same with the model file or folder [model] behind it */
    fun adapter(name: String, model: File, port: Int? = null, optim: Boolean = false, path: String? = null, fields: Map<String, String> = emptyMap()): Adapter =
        adapterOf(name, pathOf(model), port, optim, path, fields)

    private fun adapterOf(name: String, modelName: String, port: Int?, optim: Boolean, path: String?, fields: Map<String, String>): Adapter {
        val before = Adapters.saved(name) ?: AdapterSettings(name, modelName)
        return Adapters.open(before.copy(model = modelName, optim = optim, port = port ?: before.port, path = path ?: before.path, fields = fields.ifEmpty { before.fields }))
            .also { log("adapter: '$modelName' answers POST at ${it.url}; it takes ${it.takes.joinToString()}") }
    }
    /** Stops serving the model and remembers that, so it does not resume on the next start */
    fun stopServing(modelName: String) = ModelServer.stop(modelName)
    /** The predict URL of a model that is being served right now, null when it is not */
    fun servingUrl(modelName: String): String? = if (ModelServer.isListening(modelName)) readServing(modelName).url(modelName) else null
    /**
     * The last requests the model's listener answered, from AMP/models/intents/<name>/access.log, oldest first and also
     * printed: time, request id (the X-Request-Id it sent back), client, method, path, status, ms, bytes, outcome
     */
    fun accessLog(modelName: String, last: Int = 20): List<String> =
        AccessLog.tail(modelName, last).also { lines ->
            if (lines.isEmpty()) log("accessLog: no requests logged for '$modelName' yet")
            else lines.forEach { log(it.replace('\t', ' ')) }
        }

    /**
     * Starts a saved template, named as it was saved (any case) or by its id, in the background; the script goes on.
     * input waits for it to read. The run answers to job.send, job.receive, job.closeInput, job.await, job.cancel and
     * job.state, and outlives the script unless the script is stopped. An unknown name, a template of another env, a
     * ninth run, a loop of templates or too little memory is an error
     */
    fun coroutineTemplate(name: String, input: List<String> = emptyList()): TemplateRun = TemplateRuns.start(name, input, this)
    /**
     * A saved template to call like a function: `val reader by template("name")`, then reader("text") starts it on the
     * first call, gives it the line and returns its next output, on the same run each time. It throws when the template
     * failed. reader.close() closes its input and waits, reader.run is the run; it is closed for the script when that ends
     */
    fun template(name: String): TemplateDelegate = TemplateDelegate { TemplateRuns.start(name, parent = this, closesWithOwner = true) }
    /** What runs in the background: templateRuns.print(), templateRuns.cancelAll() */
    val templateRuns: TemplateRuns get() = TemplateRuns
    /**
     * The next line, waiting for one; null once input is closed. In main.kts a line typed in the console, or of standard
     * input in a bundle; in a template the next line main.kts gave it. With neither it is null at once, with a line saying so
     */
    fun input(): String? {
        log("input: nothing feeds this run, it has no console")
        return null
    }
    /** In a template: its next answer to job.receive() in main.kts. A foreground run logs the text */
    fun output(text: String) = log(text)
    /** Any value as its text, a list one element a line */
    fun output(value: Any?) = output(consoleText(value))
}

/**
 * What the console shows of a value: a string as it is, a data source as pandas' info() lays it out, a list, a set, a
 * sequence or an array one element a line, a map key: value, null as null
 */
internal fun consoleText(value: Any?): String = textOf(value, ArrayList())

/** [value] as text, inside the collections [within], the outermost first: one in itself is said to be, not gone round for ever */
private fun textOf(value: Any?, within: ArrayList<Any>): String {
    val parts: Sequence<Any?> = when {
        value == null -> return "null"
        value is String -> return value
        value is DataSource -> return value.info()
        value is OnnxTensor -> return if (value.isClosed) "$value, closed" else value.line()
        // An Iterable of its names, each of them a Path again
        value is java.nio.file.Path -> return value.toString()
        value is Map<*, *> -> value.entries.asSequence()
        value is Iterable<*> -> value.asSequence()
        value is Sequence<*> -> value
        value.javaClass.isArray -> (0 until java.lang.reflect.Array.getLength(value)).asSequence().map { java.lang.reflect.Array.get(value, it) }
        else -> return value.toString()
    }
    if (within.any { it === value }) return "(contains itself)"
    if (within.size >= DEEPEST_SHOWN) return "(nested deeper)"
    within += value
    try {
        return if (value is Map<*, *>) value.entries.joinToString("\n") { "${textOf(it.key, within)}: ${textOf(it.value, within)}" }
        else parts.joinToString("\n") { textOf(it, within) }
    } finally {
        within.removeLast()
    }
}

/** How many collections in each other the console shows */
private const val DEEPEST_SHOWN = 64

abstract class ModelCreationalInterface {
    /** Set when modelBuilder exported a module; its status is the last stored validation */
    open val modelName: String? get() = null

    fun modelStatus(): Unit {
        val name = modelName
        if (name != null) MetricsReport.load(name).asked().print()
        else logToConsole(ResponseDto(time = Instant.now(), message = "Status of model ${this.javaClass.simpleName}"))
    }

    /** The stored validation as ASCII charts: bars per label, the build history and the confusion matrix */
    fun modelChart(): Unit {
        val name = modelName ?: return logToConsole(ResponseDto(time = Instant.now(), message = "modelChart: nothing was exported", level = LogLevel.ERROR))
        MetricsReport.load(name).asked().chart().history().confusion()
    }
}
