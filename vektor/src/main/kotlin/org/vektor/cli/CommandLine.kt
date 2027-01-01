/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

/** The options every form of the command line takes, before the script, the code or the command */
data class Options(
    /** -e: the env the script or the prompt runs in; null for the one the script names, else the default */
    val env: String? = null,
    /** --amp: the AMP folder to work in; null for VEKTOR_AMP_DIR, else the default */
    val amp: String? = null,
    /** --gpu: ONNX models on the GPU, and text models of initModelOptimized where there is MLX */
    val gpu: Boolean = false,
    /** --threads: the threads a model gets on the CPU; null for one per core */
    val threads: Int? = null,
    /** -v: the internal lines too (the env sourcing, a build's phases) */
    val verbose: Boolean = false,
    /** -q: no banner at the prompt */
    val quiet: Boolean = false,
)

/** What the command line asks for */
sealed interface Invocation {
    val options: Options

    /** `vektor`: the prompt */
    data class Repl(override val options: Options) : Invocation

    /** `vektor script.kts [args]` or `vektor run script.kts`: the file as main.kts; -i then the prompt */
    data class Script(val file: String, val args: List<String>, val interactive: Boolean, override val options: Options) : Invocation

    /** `vektor -c "code"`: the code as main.kts; -i then the prompt */
    data class Code(val code: String, val interactive: Boolean, override val options: Options) : Invocation

    /** `vektor model list`: one of [Commands] with its own arguments */
    data class Command(val name: String, val args: List<String>, override val options: Options) : Invocation

    data class Version(override val options: Options = Options()) : Invocation

    /** `-h`, or `vektor model --help` */
    data class Help(val command: String? = null, override val options: Options = Options()) : Invocation

    /** Something the command line can't mean, with why; the exit code is 2 */
    data class Usage(val problem: String, override val options: Options = Options()) : Invocation
}

object CommandLine {
    /** vektor's own options, read before the command */
    val OPTIONS = setOf("-e", "--env", "--amp", "--gpu", "--threads", "-v", "--verbose", "-q", "--quiet", "-i", "-c")
    const val SHORT_USAGE = "usage: vektor [-e env] [--amp dir] [--gpu] [--threads n] [-v] [-q] [-i] [-c code | script.kts [args] | command [args]]\nTry vektor --help for more."

    private val options = listOf(
        "-c CODE" to "runs a line of code",
        "-i" to "opens the prompt after the script",
        "-e, --env NAME" to "the env to run in",
        "--amp DIR" to "the AMP folder",
        "--gpu" to "models on the GPU: ONNX through WebGPU, text models of initModelOptimized on MLX (Apple silicon)",
        "--threads N" to "a model's CPU threads",
        "-v, --verbose" to "internal lines too",
        "-q, --quiet" to "no banner",
        "--version" to "version and license",
        "-h, --help" to "this list; after a command, what it does",
    )
    /** What `vektor --help` prints: the commands, then the options, as a manual has them */
    val USAGE: String get() {
        // One column for both
        val entries = Table.entries(Commands.all.map { it.name to it.summary } + options, proseWidth()).lines()
        val (commands, flags) = entries.take(entries.size - options.size) to entries.takeLast(options.size)
        return "usage: vektor [options] [script.kts | command] [args]\n\n" + commands.joinToString("\n") + "\n\n" + flags.joinToString("\n")
    }

    /** The words of [line] as a shell splits them: on spaces, with "..." and '...' kept together */
    fun split(line: String): List<String> {
        val words = mutableListOf<String>()
        val word = StringBuilder()
        var quote: Char? = null
        var inWord = false
        for (c in line) {
            when {
                quote != null -> if (c == quote) quote = null else word.append(c)
                c == '"' || c == '\'' -> { quote = c; inWord = true }
                c.isWhitespace() -> if (inWord) { words += word.toString(); word.clear(); inWord = false }
                else -> { word.append(c); inWord = true }
            }
        }
        if (inWord) words += word.toString()
        return words
    }

    /** Reads [args] as the shell gives them; never throws, a mistake is a [Invocation.Usage] */
    fun parse(args: List<String>): Invocation {
        var options = Options()
        var interactive = false
        var i = 0
        fun value(flag: String): String? = args.getOrNull(++i)
        while (i < args.size) {
            val a = args[i]
            when {
                a == "-h" || a == "--help" -> return Invocation.Help(options = options)
                a == "--version" || a == "-V" -> return Invocation.Version(options)
                a == "-i" -> interactive = true
                a == "-v" || a == "--verbose" -> options = options.copy(verbose = true)
                a == "-q" || a == "--quiet" -> options = options.copy(quiet = true)
                a == "-e" || a == "--env" -> options = options.copy(env = value(a) ?: return Invocation.Usage("$a needs the env's name"))
                a.startsWith("--env=") -> options = options.copy(env = a.removePrefix("--env="))
                a == "--amp" -> options = options.copy(amp = value(a) ?: return Invocation.Usage("--amp needs a folder"))
                a.startsWith("--amp=") -> options = options.copy(amp = a.removePrefix("--amp="))
                a == "--gpu" -> options = options.copy(gpu = true)
                a == "--threads" || a.startsWith("--threads=") -> {
                    val n = if (a == "--threads") value(a) else a.removePrefix("--threads=")
                    options = options.copy(threads = n?.toIntOrNull()?.takeIf { it > 0 } ?: return Invocation.Usage("--threads needs a number from 1"))
                }
                a == "-c" -> {
                    val code = value(a) ?: return Invocation.Usage("-c needs the code to run")
                    return Invocation.Code(code, interactive, options)
                }
                a == "--" -> return parsePositional(args.drop(i + 1), interactive, options)
                a.startsWith("-") && a.length > 1 -> return Invocation.Usage("Unknown option $a")
                else -> return parsePositional(args.drop(i), interactive, options)
            }
            i++
        }
        return Invocation.Repl(options)
    }

    // The first word that is no option: a command's name, or the script to run with what follows as its arguments
    private fun parsePositional(rest: List<String>, interactive: Boolean, options: Options): Invocation {
        val first = rest.first()
        val command = Commands.find(first)
        return when {
            command != null && rest.getOrNull(1).let { it == "--help" || it == "-h" } -> Invocation.Help(command.name, options)
            command != null && command.name == "run" -> rest.getOrNull(1)?.let { Invocation.Script(it, rest.drop(2), interactive, options) } ?: Invocation.Usage("run needs the script's file")
            command != null -> Invocation.Command(command.name, rest.drop(1), options)
            else -> Invocation.Script(first, rest.drop(1), interactive, options)
        }
    }
}

/** A command's own arguments: `--flag`, `--option value` or `--option=value`, and the words that are neither */
class Flags(args: List<String>, valued: Set<String>, switches: Set<String> = emptySet(), passesOn: Boolean = false) {
    val words: List<String>
    private val values = mutableMapOf<String, String>()
    private val set = mutableSetOf<String>()
    /** What is wrong with the options given, for the command to refuse instead of ignoring them; null when nothing is */
    val problem: String?

    init {
        val positional = mutableListOf<String>()
        val problems = mutableListOf<String>()
        var i = 0
        while (i < args.size) {
            val a = args[i++]
            val name = a.substringBefore('=')
            when {
                a == "--" -> { positional += args.drop(i); i = args.size }
                name in valued && '=' in a -> values[name] = a.substringAfter('=')
                a in valued -> if (i < args.size) values[a] = args[i++] else problems += "$a needs a value"
                a in switches -> set += a
                name in switches -> problems += "$name takes no value"
                OPTION.matches(name) -> problems += "Unknown option $name"
                else -> {
                    positional += a
                    if (passesOn) { positional += args.drop(i); i = args.size }
                }
            }
        }
        words = positional
        problem = problems.firstOrNull()
    }

    /** The value of `--name`, null when it wasn't given */
    fun valueOf(name: String): String? = values[name]

    /** Whether `--name` was given */
    fun has(name: String): Boolean = name in set

    private companion object {
        /** `--name` or `-n`; not a number such as -5, nor a text that happens to begin with a dash */
        val OPTION = Regex("--?[A-Za-z][A-Za-z0-9_-]*")
    }
}
