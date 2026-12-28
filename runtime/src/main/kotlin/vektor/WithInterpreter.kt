@file:JvmName("Vektor")

package vektor

import org.amie.api.AmieBlock
import org.amie.api.InterpreterArguments
import org.amie.api.VInterp
import org.example.project.components.terminal.window.controller.script.ScriptLogger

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
