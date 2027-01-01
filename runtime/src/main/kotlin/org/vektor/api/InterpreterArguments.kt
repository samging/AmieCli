package org.vektor.api

import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_ENV
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import java.io.File

/** The options of [vektor.withInterpreter], written as the `vektor` command takes them; each may be left out */
internal data class InterpreterArguments(
    val engine: Engine = Engine.default,
    val env: String = DEFAULT_ENV,
    val amp: File? = null,
    /** How `vektor session list` shows the run: `library:<name>` */
    val name: String = programName(),
) {
    companion object {
        private const val KNOWN = "--gpu, --threads N, --env NAME, --amp DIR, --name NAME"

        /** Reads [arguments], a value after its option or after `=`; what it doesn't know is refused, never ignored */
        fun parse(arguments: List<String>): InterpreterArguments {
            var read = InterpreterArguments()
            val left = ArrayDeque(arguments)
            while (left.isNotEmpty()) {
                val argument = left.removeFirst()
                val option = argument.substringBefore('=')
                fun value(): String = (if ('=' in argument) argument.substringAfter('=') else left.removeFirstOrNull())
                    ?.takeIf { it.isNotBlank() } ?: throw IllegalArgumentException("$option needs a value")
                read = when (option) {
                    "--gpu" -> {
                        require('=' !in argument) { "--gpu takes no value" }
                        read.copy(engine = read.engine.copy(gpu = true))
                    }
                    "--threads" -> value().let { n -> read.copy(engine = read.engine.copy(threads = n.toIntOrNull() ?: throw IllegalArgumentException("--threads takes a number, not $n"))) }
                    "-e", "--env" -> read.copy(env = value())
                    "--amp" -> read.copy(amp = File(value()))
                    "--name" -> read.copy(name = value())
                    else -> throw IllegalArgumentException("withInterpreter doesn't know '$argument'; it takes $KNOWN")
                }
            }
            return read
        }

        /** The same for a model opened on its own: it has no run, so no env and no name of one */
        fun parseOpening(arguments: List<String>): InterpreterArguments {
            arguments.map { it.substringBefore('=') }.firstOrNull { it in setOf("-e", "--env", "--name") }?.let {
                throw IllegalArgumentException("$it is for a run: withInterpreter(\"$it\", ...) { } takes it. Opening a model takes --gpu, --threads N, --amp DIR")
            }
            return parse(arguments)
        }

        private fun programName(): String =
            System.getProperty("sun.java.command").orEmpty().substringBefore(' ').substringAfterLast('/').substringAfterLast('.').ifEmpty { "program" }
    }
}
