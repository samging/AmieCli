@file:JvmName("vektor")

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
 * - `--gpu`: the ONNX models the block opens run on the GPU. Where there is none, opening one fails and says so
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

/** The same for Java, the options after the block: `withInterpreter(vektor -> vektor.initModel("sst2").predict(text), "--gpu")` */
@Throws(Exception::class)
fun <T> withInterpreter(block: VektorBlock<T>, vararg arguments: String): T =
    VInterp.within(InterpreterArguments.parse(arguments.asList())) { block.run(it) }

// The rest of the interpreter for a program that needs no block, called by the library's name: `vektor.initModel("sst2")`, in
// Kotlin with no import, in Java with `import vektor.vektor`

/**
 * The model [name] names (in AMP/models), opened as a script's initModel opens
 * it: tested the first time and marked as checked in AMP/models/checks.json, and from then on opened as [openModel] does. It
 * stays open until it is closed: `vektor.initModel("sst2").use { println(it.predict("I love it")) }`.
 *
 * [arguments] are the options of [withInterpreter] that say how a model runs: `--gpu`, `--threads N` and `--amp DIR`
 */
fun initModel(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModel(name) }

/** The same for a model file or folder: `vektor.initModel(File("model.onnx"))` */
fun initModel(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModel(model) }

/**
 * The model [name] names, opened without a test: only one marked as checked, whose files are still the ones that were. Any
 * other is refused; [initModel] checks it. The [arguments] are [initModel]'s
 */
fun openModel(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModel(name) }

/** The same for a model file or folder: `vektor.openModel(File("model.onnx"))` */
fun openModel(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModel(model) }

/** [initModel] on ExecuTorch when the model converts (kept converted), else on ONNX Runtime: a script's initModelOptimized */
fun initModelOptimized(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelOptimized(name) }

/** The same for a model file or folder: `vektor.initModelOptimized(File("model.onnx"))` */
fun initModelOptimized(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelOptimized(model) }

/** What [initModelOptimized] made of the model, opened without the digest, the conversion and the tests; refused when it isn't marked as checked */
fun openModelOptimized(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModelOptimized(name) }

/** The same for a model file or folder: `vektor.openModelOptimized(File("model.onnx"))` */
fun openModelOptimized(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openModelOptimized(model) }

/**
 * The model [name] names, opened with no check at all: no test, and no look at the mark, so also one that failed or whose test
 * crashed. For a model you know is fine; it asks nothing and marks nothing
 */
fun initModelForce(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelForce(name) }

/** The same for a model file or folder: `vektor.initModelForce(File("model.onnx"))` */
fun initModelForce(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelForce(model) }

/** [initModelOptimized] with no check at all: its program is neither compared with its source nor tested */
fun initModelOptimizedForce(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelOptimizedForce(name) }

/** The same for a model file or folder: `vektor.initModelOptimizedForce(File("model.onnx"))` */
fun initModelOptimizedForce(model: File, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.initModelOptimizedForce(model) }

/**
 * The Hugging Face [repo] (owner/name or its address) imported into AMP/models as [name], the repo's own when blank;
 * nothing downloaded when it is there already. Answers the name to open it by
 */
@JvmOverloads
fun importFromHuggingFace(repo: String, name: String = ""): String = VInterp.importFromHuggingFace(repo, name)

/**
 * The models the JSON file [models] describes, each imported as above, `vektor.importFromHuggingFace(File("models.json"))`; the names to
 * open them by, in the file's order:
 *
 * ```json
 * {"models": [{"repo": "owner/name", "name": "mine"}, "owner/other"]}
 * ```
 * One that can't be had doesn't keep the rest from coming in: the exception at the end names every one that is missing
 */
fun importFromHuggingFace(models: File): List<String> = VInterp.importFromHuggingFace(models)

/** Uses [folder] as the AMP folder: only before anything else used Vektor, one per process */
fun useAmp(folder: File) = VInterp.useAmp(folder)

/** The AMP folder in use */
fun amp(): File = VInterp.amp()

/** The install these classes came from; null outside one */
fun home(): File? = VInterp.home()

/** The interpreter's whole API with nothing managed: what it opens stays open until it is closed or terminated */
fun script(): ScriptLogger = VInterp.script()

/** Where the lines the API logs go, besides AMP/logs.txt; null stops it */
fun onLog(lines: Consumer<String>?) = VInterp.onLog(lines)

/** The sessions open in this process, one line each, as `vektor session list` shows them */
fun sessions(): List<String> = VInterp.sessions()

/** Closes every session open of the model [what] (`terminate("sst2")`), or the one of a `#id` or a name as [sessions] shows it, or all for `all`; how many closed */
fun terminate(what: String): Int = VInterp.terminate(what)
