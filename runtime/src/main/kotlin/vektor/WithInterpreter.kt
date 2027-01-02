@file:JvmName("vektor")
@file:JvmMultifileClass

package vektor

import org.vektor.api.VektorBlock
import org.vektor.api.InterpreterArguments
import org.vektor.api.VInterp
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import java.io.File
import java.util.function.Consumer

/**
 * Runs [block] with the interpreter's whole API, as a main.kts has it, and closes what the block opened when it ends,
 * however it ends:
 *
 * ```kotlin
 * import vektor.withInterpreter
 *
 * fun main() = withInterpreter {
 *     println(initModel("sst2").predict("I love it"))
 * }
 * ```
 *
 * [arguments] are the interpreter's options, all optional, written as for the `vektor` command, so a program can hand
 * over its own: `fun main(args: Array<String>) = withInterpreter(*args) { ... }`. Without them the block runs on the
 * CPU, in the default env.
 *
 * - `--gpu`: what the block opens runs on the GPU: an ONNX model through WebGPU (Metal, Direct3D 12 or Vulkan), and a text
 *   model of [ScriptLogger.initModelOptimized] on MLX, on a Mac with Apple silicon. Where there is no GPU, opening an ONNX
 *   model fails and says so; where there is no MLX, the text model runs on the CPU and says why
 * - `--threads N`: how many threads a model gets on the CPU; one per core otherwise
 * - `--env NAME`: the env, with its packages and groups
 * - `--amp DIR`: the AMP folder; one per process, so only before anything else used it
 * - `--name NAME`: how `vektor session list` shows the run; the program's name otherwise
 *
 * What the block answers must not be a model it opened, which is closed by then. An option it doesn't know is an
 * [IllegalArgumentException]
 */
@JvmSynthetic
@JvmName("withInterpreterBlock")
fun <T> withInterpreter(vararg arguments: String, block: ScriptLogger.() -> T): T =
    VInterp.within(InterpreterArguments.parse(arguments.asList())) { it.block() }

/** The same for Java, the options after the block: `withInterpreter(api -> initModel("sst2").predict(text), "--gpu")` */
@Throws(Exception::class)
fun <T> withInterpreter(block: VektorBlock<T>, vararg arguments: String): T =
    VInterp.within(InterpreterArguments.parse(arguments.asList())) { block.run(it) }

// The rest of the interpreter for a program that needs no block, each imported by its name and called bare, `initModel("sst2")`:
// in Kotlin `import vektor.initModel`, in Java `import static vektor.vektor.initModel`

/**
 * The model [name] names (in AMP/models), opened as a script's initModel opens
 * it: tested the first time and marked as checked in AMP/models/checks.json, and from then on opened as [openModel] does. It
 * stays open until it is closed: `initModel("sst2").use { println(it.predict("I love it")) }`.
 *
 * [arguments] are the options of [withInterpreter] that say how a model runs: `--gpu`, `--threads N` and `--amp DIR`
 */
fun initModel(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModel(name) }

/** The same for a model file or folder: `initModel(File("model.onnx"))` */
fun initModel(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModel(model) }

/**
 * The model [name] names, opened without a test: only one marked as checked, whose files are still the ones that were. Any
 * other is refused; [initModel] checks it. The [arguments] are [initModel]'s
 */
fun openModel(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModel(name) }

/** The same for a model file or folder: `openModel(File("model.onnx"))` */
fun openModel(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModel(model) }

/** [initModel] on ExecuTorch when the model converts (kept converted), else on ONNX Runtime: a script's initModelOptimized */
@JvmOverloads
fun initModelOptimized(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelOptimized(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `initModelOptimized(File("model.onnx"))` */
@JvmOverloads
fun initModelOptimized(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelOptimized(model, inputShape, backend, dtype, sequenceLength, from) }

/** What [initModelOptimized] made of the model, opened without the digest, the conversion and the tests; refused when it isn't marked as checked */
@JvmOverloads
fun openModelOptimized(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().openModelOptimized(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `openModelOptimized(File("model.onnx"))` */
@JvmOverloads
fun openModelOptimized(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().openModelOptimized(model, inputShape, backend, dtype, sequenceLength, from) }

/**
 * [initModelOptimized] with the program's memory bounded: its weights are mapped from a file beside it, which the system drops
 * when it needs the memory and reads again. It answers the same. One that can't be bounded, since it runs on ONNX Runtime only or
 * the disk has no room for the file, is refused with the reason. A model of [modelBuilder] stays on ONNX Runtime, its encoder mapped
 */
@JvmOverloads
fun initModelBounded(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelBounded(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `initModelBounded(File("model.onnx"))` */
@JvmOverloads
fun initModelBounded(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelBounded(model, inputShape, backend, dtype, sequenceLength, from) }

/** What [initModelBounded] or [initModelOptimized] made of the model, opened bounded without the tests; refused when it isn't marked as checked */
@JvmOverloads
fun openModelBounded(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().openModelBounded(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `openModelBounded(File("model.onnx"))` */
@JvmOverloads
fun openModelBounded(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().openModelBounded(model, inputShape, backend, dtype, sequenceLength, from) }

/**
 * The model [name] names, opened with no check at all: no test, and no look at the mark, so also one that failed or whose test
 * crashed. For a model you know is fine; it asks nothing and marks nothing
 */
fun initModelForce(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelForce(name) }

/** The same for a model file or folder: `initModelForce(File("model.onnx"))` */
fun initModelForce(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelForce(model) }

/** [initModelOptimized] with no check at all: its program is neither compared with its source nor tested */
@JvmOverloads
fun initModelOptimizedForce(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelOptimizedForce(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `initModelOptimizedForce(File("model.onnx"))` */
@JvmOverloads
fun initModelOptimizedForce(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelOptimizedForce(model, inputShape, backend, dtype, sequenceLength, from) }

/** [initModelBounded] with no check at all: its program is neither compared with its source nor tested */
@JvmOverloads
fun initModelBoundedForce(
    name: String, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelBoundedForce(name, inputShape, backend, dtype, sequenceLength, from) }

/** The same for a model file or folder: `initModelBoundedForce(File("model.onnx"))` */
@JvmOverloads
fun initModelBoundedForce(
    model: File, vararg arguments: String,
    inputShape: LongArray? = null, backend: String = "xnnpack", dtype: String = "float32", sequenceLength: Int = 128, from: String? = null,
): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.script().initModelBoundedForce(model, inputShape, backend, dtype, sequenceLength, from) }

/**
 * The Hugging Face [repo] (owner/name or its address) imported into AMP/models as [name], the repo's own when blank;
 * nothing downloaded when it is there already. Answers the name to open it by
 */
@JvmOverloads
fun importFromHuggingFace(repo: String, name: String = ""): String = VInterp.importFromHuggingFace(repo, name)

/**
 * The models the JSON file [models] describes, each imported as above, `importFromHuggingFace(File("models.json"))`; the names to
 * open them by, in the file's order:
 *
 * ```json
 * {"models": [{"repo": "owner/name", "name": "mine"}, "owner/other"]}
 * ```
 * One that can't be had doesn't keep the rest from coming in: the exception at the end names every one that is missing
 */
fun importFromHuggingFace(models: File): List<String> = VInterp.importFromHuggingFace(models)

/**
 * The models of the merged graph [groupedGraph] run one after another on the set [params] of its record's debugParams, as
 * `vektor group debug --paramsFrom one --on dummy-chain` does: `debug(params = "one", groupedGraph = "dummy-chain")`. Its files are
 * first held against the SHA-256 in the record, and a model that isn't where it was is looked for in AMP/models by it; one
 * that changed is an [IllegalStateException], an unknown graph or set an [IllegalArgumentException]
 */
fun debug(params: String, groupedGraph: String): GraphDebug = VInterp.script().debug(params, groupedGraph)

/** The same for a merged .onnx file with its record beside it */
fun debug(params: String, groupedGraph: File): GraphDebug = VInterp.script().debug(params, groupedGraph)

/** Uses [folder] as the AMP folder: only before anything else used Vektor, one per process */
fun useAmp(folder: File) = VInterp.useAmp(folder)

/** The AMP folder in use */
fun amp(): File = VInterp.amp()

/** The install these classes came from; null outside one */
fun home(): File? = VInterp.home()

/** The interpreter's whole API as one object. Each of its calls is imported by its name now, `import vektor.modelBuilder` */
@Deprecated("Import the call itself, such as vektor.modelBuilder, vektor.readFile or vektor.ortScopes.ortStatic, and call it bare")
fun script(): ScriptLogger = VInterp.script()

/** Where the lines the API logs go, besides AMP/logs.txt; null stops it */
fun onLog(lines: Consumer<String>?) = VInterp.onLog(lines)

/** The sessions open in this process, one line each, as `vektor session list` shows them */
fun sessions(): List<String> = VInterp.sessions()

/** Closes every session open of the model [what] (`terminate("sst2")`), or the one of a `#id` or a name as [sessions] shows it, or all for `all`; how many closed. A model that is answering goes on and stays open: an IllegalStateException says so */
fun terminate(what: String): Int = VInterp.terminate(what)
