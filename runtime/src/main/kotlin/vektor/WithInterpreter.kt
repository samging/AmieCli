@file:JvmName("Vektor")

package vektor

import org.amie.api.AmieBlock
import org.amie.api.InterpreterArguments
import org.amie.api.VInterp
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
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
 *     println(initMod("sst2").predict("I love it"))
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

/** The same for Java, the options after the block: `withInterpreter(amie -> amie.initMod("sst2").predict(text), "--gpu")` */
@Throws(Exception::class)
fun <T> withInterpreter(block: AmieBlock<T>, vararg arguments: String): T =
    VInterp.within(InterpreterArguments.parse(arguments.asList())) { block.run(it) }

// The calls of [VInterp], each a function of its own, for a program that needs no block

/**
 * The model [name] names (in AMP/models, or an ONNX, .pt2 or .pte file by its path), opened as a script's initMod opens
 * it. It stays open until it is closed: `withInterpreterOpen("sst2").use { println(it.predict("I love it")) }`.
 *
 * [arguments] are the options of [withInterpreter] that say how a model runs: `--gpu`, `--threads N` and `--amp DIR`
 */
fun withInterpreterOpen(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.open(name) }

/** The same on ExecuTorch when the model converts (kept converted), else on ONNX Runtime: a script's initModOptim */
fun withInterpreterOpenOptim(name: String, vararg arguments: String): InteractionModel =
    VInterp.opening(InterpreterArguments.parseOpening(arguments.asList())) { VInterp.openOptim(name) }

/**
 * The Hugging Face [repo] (owner/name or its address) imported into AMP/models as [name], the repo's own when blank;
 * nothing downloaded when it is there already. Answers the name to open it by
 */
@JvmOverloads
fun withInterpreterImportFromHub(repo: String, name: String = ""): String = VInterp.importFromHub(repo, name)

/** Uses [folder] as the AMP folder: only before anything else used Vektor, one per process */
fun withInterpreterUseAmp(folder: File) = VInterp.useAmp(folder)

/** The AMP folder in use */
fun withInterpreterAmp(): File = VInterp.amp()

/** The install these classes came from; null outside one */
fun withInterpreterHome(): File? = VInterp.home()

/** The interpreter's whole API with nothing managed: what it opens stays open until it is closed or terminated */
fun withInterpreterScript(): ScriptLogger = VInterp.script()

/** Where the lines the API logs go, besides AMP/logs.txt; null stops it */
fun withInterpreterOnLog(lines: Consumer<String>?) = VInterp.onLog(lines)

/** The sessions open in this process, one line each, as `vektor session list` shows them */
fun withInterpreterSessions(): List<String> = VInterp.sessions()

/** Closes the session of [what] (its name or #id), or every one for `all`; how many closed */
fun withInterpreterTerminate(what: String): Int = VInterp.terminate(what)
