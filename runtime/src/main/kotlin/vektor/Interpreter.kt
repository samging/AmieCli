@file:JvmName("vektor")
@file:JvmMultifileClass

package vektor

import org.example.project.components.terminal.conversion.ConvertedModel
import org.example.project.components.terminal.window.controller.huggingFace.HuggingFaceScript
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.Architecture
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.BuildOptions
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.EmbeddingCache
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.FineTuneOptions
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.FineTunePlan
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.LabelQueue
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.SEARCH_HIDDEN
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.SEARCH_RATES
import org.example.project.components.terminal.window.controller.modules.MetricsReport
import org.example.project.components.terminal.window.controller.modules.ModelGroups
import org.example.project.components.terminal.window.controller.modules.ModelSwarm
import org.example.project.components.terminal.window.controller.modules.ModelVersions
import org.example.project.components.terminal.window.controller.modules.SessionMod
import org.example.project.components.terminal.window.controller.pluginEngine.JarPackages
import org.example.project.components.terminal.window.controller.runtime.Adapter
import org.example.project.components.terminal.window.controller.script.ModelCreationalInterface
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import org.example.project.components.terminal.window.controller.script.ShellResult
import org.example.project.components.terminal.window.controller.script.TemplateDelegate
import org.example.project.components.terminal.window.controller.script.TemplateRun
import org.example.project.components.terminal.window.controller.script.TemplateRuns
import org.example.project.components.terminal.window.controller.sourceFile.DataSource
import org.vektor.api.VInterp
import java.io.File

// The calls of a script for a program, each imported by its name, as vektor.initModel is: import vektor.modelBuilder. They are the
// calls of ScriptLogger, which say more of each. InterpreterImportsTest holds the two together: a new call there is one here

private val api: ScriptLogger get() = VInterp.script()

// Training

/** The labeled csv [file], its text and label columns found: `readFile(File("train.csv"))`; null when it can't be read */
fun readFile(file: File): DataSource? = api.readFile(file)

/**
 * The labeled texts [name] of github.com/samging/VektorData, downloaded once into AMP/datasets, its test rows related to it:
 * `modelBuilder("house-commands", dataset("house-commands"))`. [update] downloads it again
 */
@JvmOverloads
fun dataset(name: String, update: Boolean = false): DataSource = api.dataset(name, update)

/** Gives [train] the file [test], which a model trained on it is measured on */
fun relate(train: DataSource?, test: File): DataSource? = api.relate(train, test)

/** The rows of a csv by their number, and how many; [column] keeps that one only */
@JvmOverloads
fun sourceFile(file: File, column: String = ""): Pair<Int, Map<Int, List<String>>> = api.sourceFile(file, column)

/** Whether a build could start on [data], saying what it would clean, drop and refuse */
fun checkData(data: Any?): Boolean = api.checkData(data)

/**
 * A model that tells the labels of [data] apart, trained and kept as [modelName]:
 * `modelBuilder("chat-router", readFile(File("chats.csv")))`. [initModel] and [initModelBounded] open it by that name
 */
fun modelBuilder(modelName: String, data: DataSource?): ModelCreationalInterface = api.modelBuilder(modelName, data)

/** The same build with [buildOptions] */
fun modelBuilder(modelName: String, data: DataSource?, options: BuildOptions): ModelCreationalInterface = api.modelBuilder(modelName, data, options)

/** The same on the rows [rows] gives: lists of text and label, pairs, or a map from a label to its texts */
fun modelBuilder(modelName: String, rows: (Any) -> Any): ModelCreationalInterface = api.modelBuilder(modelName, rows)

/** The same with [buildOptions] */
fun modelBuilder(modelName: String, options: BuildOptions, rows: (Any) -> Any): ModelCreationalInterface = api.modelBuilder(modelName, options, rows)

/** One head for a build to try: its hidden layers and how it is trained */
@JvmOverloads
fun architecture(
    hidden: List<Int> = listOf(16), epochs: Int = 150, batchSize: Int = 16, learningRate: Double = 0.01, activation: String = "Relu",
    weightDecay: Double = 0.0, dropout: Double = 0.0, labelSmoothing: Double = 0.0, schedule: String = "constant", warmupEpochs: Int = 0,
    patience: Int = 0, name: String? = null,
): Architecture = api.architecture(hidden, epochs, batchSize, learningRate, activation, weightDecay, dropout, labelSmoothing, schedule, warmupEpochs, patience, name)

/** How a build goes: the heads to compare, what to pick by, the share it is measured on */
@JvmOverloads
fun buildOptions(
    candidates: List<Architecture> = Architecture.DEFAULT_CANDIDATES, pickBy: String = "macroF1", preprocess: Boolean = true,
    validationFraction: Double = 0.2, seed: Int = 42, balanceClasses: Boolean = false, keepTexts: Boolean = true, folds: Int = 0,
    calibrate: Boolean = false, cacheEmbeddings: Boolean = true, keepMistakes: Int = 25,
): BuildOptions = api.buildOptions(candidates, pickBy, preprocess, validationFraction, seed, balanceClasses, keepTexts, folds, calibrate, cacheEmbeddings, keepMistakes)

/** The heads of every combination, or [trials] of them, for [buildOptions] */
@JvmOverloads
fun searchSpace(
    hidden: List<List<Int>> = SEARCH_HIDDEN, learningRates: List<Double> = SEARCH_RATES, epochs: List<Int> = listOf(150),
    batchSizes: List<Int> = listOf(16), activations: List<String> = listOf("Relu"), dropouts: List<Double> = listOf(0.0),
    weightDecays: List<Double> = listOf(0.0), patience: Int = 0, trials: Int = 0, seed: Int = 42,
): List<Architecture> = api.searchSpace(hidden, learningRates, epochs, batchSizes, activations, dropouts, weightDecays, patience, trials, seed)

/** The model [modelName] trained on with the rows of [data] */
@JvmOverloads
fun fineTune(modelName: String, data: Any?, options: FineTuneOptions = FineTuneOptions()): ModelCreationalInterface = api.fineTune(modelName, data, options)

/** How a [fineTune] goes */
@JvmOverloads
fun fineTuneOptions(
    epochs: Int = 40, learningRate: Double = 0.002, batchSize: Int = 16, stayNear: Double = 0.01, replay: Boolean = true,
    replayPerLabel: Int = 200, freeze: Int = 0, balanceClasses: Boolean = true, validationFraction: Double = 0.2, seed: Int = 42,
    preprocess: Boolean = true, patience: Int = 0, calibrate: Boolean = false, cacheEmbeddings: Boolean = true, keepMistakes: Int = 25,
    minNewLabelRows: Int = 3,
): FineTuneOptions = api.fineTuneOptions(
    epochs, learningRate, batchSize, stayNear, replay, replayPerLabel, freeze, balanceClasses, validationFraction, seed, preprocess, patience,
    calibrate, cacheEmbeddings, keepMistakes, minNewLabelRows,
)

/** What a [fineTune] on [data], or on the labeled rows of the model's queue, would do */
@JvmOverloads
fun planFineTune(modelName: String, data: Any? = null, options: FineTuneOptions = FineTuneOptions()): FineTunePlan = api.planFineTune(modelName, data, options)

/** Makes the model's scores honest, by the rows of [data] */
fun calibrate(modelName: String, data: Any?): ModelCreationalInterface = api.calibrate(modelName, data)

/** The versions kept of the model, the newest last */
fun versions(modelName: String): List<ModelVersions.Version> = api.versions(modelName)

/** The model answers as its version [version] again */
fun rollback(modelName: String, version: Int): Boolean = api.rollback(modelName, version)

/** A csv of the texts the model is least sure of, to fill the labels in */
@JvmOverloads
fun textsToLabel(modelName: String, file: File? = null, limit: Int = 50, diverse: Boolean = false): File? = api.textsToLabel(modelName, file, limit, diverse)

/** Puts [text] with its right [label] into the model's queue, for a [fineTune] */
fun teach(modelName: String, text: String, label: String): File? = api.teach(modelName, text, label)

/** The rows of the model's queue */
fun queue(modelName: String): List<LabelQueue.Row> = api.queue(modelName)

/** The queue with the scores the model gives its texts now */
fun regradeQueue(modelName: String): List<LabelQueue.Row> = api.regradeQueue(modelName)

/** The sentence vectors kept on disk: `embeddingCache.clear()` */
val embeddingCache: EmbeddingCache get() = api.embeddingCache

// How a model does

/** The last measures of the model, by label */
@JvmOverloads
fun validateMetrics(modelName: String, labels: List<String> = emptyList()): MetricsReport = api.validateMetrics(modelName, labels)

/** The same as bars */
@JvmOverloads
fun metricsChart(modelName: String, labels: List<String> = emptyList()): MetricsReport = api.metricsChart(modelName, labels)

/** The measures of every build of the model */
fun metricsHistory(modelName: String): MetricsReport = api.metricsHistory(modelName)

/** Which labels the model takes for which */
fun confusionMatrix(modelName: String): MetricsReport = api.confusionMatrix(modelName)

/** The texts it got wrong when it was last measured */
fun mistakes(modelName: String): MetricsReport = api.mistakes(modelName)

/** The rows that look mislabeled */
fun suspects(modelName: String): MetricsReport = api.suspects(modelName)

/** How far its scores can be believed */
fun calibrationChart(modelName: String): MetricsReport = api.calibrationChart(modelName)

/** How the training went, epoch by epoch */
fun trainingCurves(modelName: String): MetricsReport = api.trainingCurves(modelName)

// Models

/** Whether AMP has a model of that name: `if (!hasModel("x")) modelBuilder("x", data)` */
fun hasModel(modelName: String): Boolean = api.hasModel(modelName)

/** The model shared with who else asks for it, until the last closes it */
fun sessionMod(modelName: String): SessionMod = api.sessionMod(modelName)

/** The same for [block] */
fun <T> sessionMod(modelName: String, block: SessionMod.() -> T): T = api.sessionMod(modelName, block)

/** The model shared as [sessionMod] shares it, once for each program that asks */
fun sharedModel(modelName: String): SessionMod = api.sharedModel(modelName)

/** The same for [block] */
fun <T> sharedModel(modelName: String, block: SessionMod.() -> T): T = api.sharedModel(modelName, block)

/** The models of the group [name], asked together */
fun group(name: String): ModelSwarm = api.group(name)

/** The model groups: `groups.names()`, `groups.create("name", listOf("a", "b"))` */
val groups: ModelGroups get() = api.groups

/** The package jars of the env */
val packages: JarPackages get() = api.packages

/** The Hugging Face Hub: looking for models and what they hold */
val huggingFace: HuggingFaceScript get() = api.huggingFace

/** The model file [file] opened as it is, whatever made it; null when it can't be */
fun importModel(file: File): InteractionModel? = api.importModel(file)

/** The same for an ONNX file */
fun importModelOnnx(file: File): InteractionModel? = api.importModelOnnx(file)

/** The model [what] converted to another format, `convertModel("sst2", convert.PTE)`, and kept in AMP or written to [output] */
@JvmOverloads
fun convertModel(
    what: String, to: convert, output: File? = null, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
): ConvertedModel = api.convertModel(what, to, output, inputShape, backend, dtype, sequenceLength)

/** The same for a model file */
@JvmOverloads
fun convertModel(
    what: File, to: convert, output: File? = null, inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128,
): ConvertedModel = api.convertModel(what, to, output, inputShape, backend, dtype, sequenceLength)

/** The people, places and organisations of [text], a tag for each token */
fun namedEntities(text: String): List<String> = api.namedEntities(text)

/** What the text encoder makes of [text], a vector for each token */
@JvmOverloads
fun forwardContext(text: String, tokens: (LongArray) -> Unit = {}): Array<Array<FloatArray>>? = api.forwardContext(text, tokens)

/** Keeps [json] as [name] in AMP */
fun saveState(name: String, json: String) = api.saveState(name, json)

/** What [saveState] kept as [name]; null without it */
fun loadState(name: String): String? = api.loadState(name)

/** The names [saveState] kept something by */
fun listStates(): List<String> = api.listStates()

/** Runs [block] without the lines of what models answer */
fun <T> quietly(block: () -> T): T = api.quietly(block)

// Serving

/** Serves the model over HTTP; its address, or null when it could not start. null keeps what its serving.json says */
@JvmOverloads
fun serve(
    modelName: String, port: Int? = null, host: String? = null, path: String? = null, methods: List<String>? = null, minScore: Double? = null, fallbackLabel: String? = null,
): String? = api.serve(modelName, port, host, path, methods, minScore, fallbackLabel)

/** Stops serving the model */
fun stopServing(modelName: String) = api.stopServing(modelName)

/** Where the model is served now; null when it isn't */
fun servingUrl(modelName: String): String? = api.servingUrl(modelName)

/** The last requests it answered, the oldest first */
@JvmOverloads
fun accessLog(modelName: String, last: Int = 20): List<String> = api.accessLog(modelName, last)

/** One address for whichever model answers now: `adapter("vision", "resnet-18").use("yolov10n")` puts another behind it */
@JvmOverloads
fun adapter(name: String, modelName: String, port: Int? = null, optim: Boolean = false, path: String? = null, fields: Map<String, String> = emptyMap()): Adapter =
    api.adapter(name, modelName, port, optim, path, fields)

/** The same with a model file or folder behind it */
@JvmOverloads
fun adapter(name: String, model: File, port: Int? = null, optim: Boolean = false, path: String? = null, fields: Map<String, String> = emptyMap()): Adapter =
    api.adapter(name, model, port, optim, path, fields)

// Templates, scripts and commands

/** A saved template to call like a function, started by its first call: `val shout by template("shout")` */
fun template(name: String): TemplateDelegate = api.template(name)

/** Starts a saved template in the background */
@JvmOverloads
fun coroutineTemplate(name: String, input: List<String> = emptyList()): TemplateRun = api.coroutineTemplate(name, input)

/** What runs in the background: `templateRuns.print()` */
val templateRuns: TemplateRuns get() = api.templateRuns

/** Runs [command] in the person's shell and waits for it */
@JvmOverloads
fun shell(command: String, dir: File? = null, timeoutSeconds: Int = 120, env: Map<String, String> = emptyMap()): ShellResult = api.shell(command, dir, timeoutSeconds, env)

/** Runs the script [file] with [args], which arrive as they are */
@JvmOverloads
fun shellScript(file: File, args: List<String> = emptyList(), dir: File? = null, timeoutSeconds: Int = 120, env: Map<String, String> = emptyMap()): ShellResult =
    api.shellScript(file, args, dir, timeoutSeconds, env)

/** The script or template [script] as a bundle that runs without Vektor; its folder, null when nothing was written */
@JvmOverloads
fun exportJvm(script: String = "main.kts", to: File? = null, anyway: Boolean = false, planOnly: Boolean = false, compiled: Boolean = true): File? =
    api.exportJvm(script, to, anyway, planOnly, compiled)

/** The same for a script file */
@JvmOverloads
fun exportJvm(script: File, to: File? = null, anyway: Boolean = false, planOnly: Boolean = false, compiled: Boolean = true): File? =
    api.exportJvm(script, to, anyway, planOnly, compiled)

// What went wrong

/** [block], or what [handler] makes of what it threw */
fun <T> handleBy(handler: (Throwable) -> T, block: () -> T): T = api.handleBy(handler, block)

/** What to do about an error, in words */
fun handleBy(error: Throwable): String = api.handleBy(error)

/** The same for an error's text */
fun handleBy(message: String): String = api.handleBy(message)

/** The same for its lines */
fun handleBy(lines: List<String>): String = api.handleBy(lines)

/** The same for the last errors */
fun handleBy(): String = api.handleBy()

/** The last lines that said an error */
@JvmOverloads
fun errorLog(last: Int = 20): List<String> = api.errorLog(last)
