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

import org.example.project.FormerName
import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_PROFILE
import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.script.SandboxApi
import org.jline.reader.EndOfFileException
import org.jline.reader.LineReader
import org.jline.reader.LineReaderBuilder
import org.jline.reader.UserInterruptException
import org.jline.terminal.Terminal
import org.jline.terminal.TerminalBuilder
import org.jline.utils.InfoCmp
import sun.misc.Signal
import java.io.File
import java.util.logging.Level
import java.util.logging.Logger

/**
 * What the lines typed at a prompt mean, as python's prompt reads them: a line beginning with `:` is a command of
 * the prompt (`help`, `help(word)`, `quit` and `exit` are too, bare or with `()`, as python has them), `session list` is a
 * command line of vektor run here, with `vektor` before it or without ([commandLine]), a whole piece of script runs, and one that isn't whole yet waits at `...` for the rest. A blank line
 * sends a block as it is, unless a bracket is still open. Pure, so a test can type at it.
 */
class ReplInput(private val isComplete: (String) -> Boolean = HeadlessVektor::isComplete, private val hasClosedBrackets: (String) -> Boolean = HeadlessVektor::hasClosedBrackets) {
    sealed interface Action {
        /** Nothing to do: a blank line at the first prompt */
        data object Nothing : Action
        /** More lines are wanted: the prompt is `...` */
        data object More : Action
        /** A whole piece of script */
        data class Run(val code: String) : Action
        /** `:name rest` */
        data class Command(val name: String, val rest: String) : Action
    }

    private val pending = mutableListOf<String>()
    private val own = mutableSetOf<String>()

    /** Whether a block waits for its rest */
    val continuing: Boolean get() = pending.isNotEmpty()

    /** The block typed so far, as one text */
    val block: String get() = pending.joinToString("\n")

    fun feed(line: String): Action {
        if (pending.isEmpty()) {
            val text = line.trim()
            if (text.isEmpty()) return Action.Nothing
            if (text.startsWith(":")) {
                val words = text.drop(1).split(Regex("\\s+"), limit = 2)
                return Action.Command(words[0].lowercase(), words.getOrElse(1) { "" }.trim())
            }
            bare(text)?.let { return it }
            commandLine(text)?.let { return Action.Command("vektor", it) }
        }
        pending += line.trimEnd()
        val code = block
        return when {
            isComplete(code) || line.isBlank() && hasClosedBrackets(code) -> Action.Run(take().trimEnd().also(::defines))
            else -> Action.More
        }
    }

    /** Notes what [code] names, for a name of a command that is a value of the script's from now on */
    fun defines(code: String) {
        DEFINED.findAll(code).forEach { m -> own += NAME.findAll(m.groupValues[1]).map { it.value } }
    }

    /** Nothing is defined any more */
    fun reset() = own.clear()

    /**
     * The command line [text] is, without its `vektor`; null for script. A command's name with a word after it, `session list`,
     * is no Kotlin, and neither is the name alone, unless the script has a value of that name: then `model` is the value and
     * only one of the command's own actions, `model list`, the command
     */
    private fun commandLine(text: String): String? {
        COMMAND_LINE.matchEntire(text)?.let { return it.groupValues[1].trim() }
        val (name, rest) = BARE_COMMAND.matchEntire(text)?.destructured ?: return null
        val action = rest.substringBefore(' ')
        val command = Commands.find(name)
            // The plural is no command: run as one, it says what the name is
            ?: return text.takeIf { Commands.find(name.removeSuffix("s"))?.hasAction(action) == true }
        return text.takeIf { name !in own || command.hasAction(action) }
    }

    /** Drops the block typed so far, as Ctrl+C does */
    fun drop() = pending.clear()

    private fun take(): String = block.also { pending.clear() }

    /** `help`, `help(word)`, `quit` and `exit`, bare or with `()`, as the colon commands they stand for; null for script */
    private fun bare(text: String): Action.Command? {
        val match = BARE.matchEntire(text) ?: return null
        val word = match.groupValues[2].trim().trim('"', '\'')
        return when {
            match.groupValues[1] != "help" -> Action.Command("quit", "")
            word.isEmpty() -> Action.Command("help", "")
            else -> Action.Command("api", word)
        }
    }

    private companion object {
        /** `vektor env new prod`: the interpreter's own command line, typed where a script line goes */
        val COMMAND_LINE = Regex("""vektor\s+(\S.*)""")
        /** A name, alone or with a word, a text, a path or an option after it; `run { }`, `group ("x")` and `model = 1` are script */
        val BARE_COMMAND = Regex("""([a-z]+)(?:\s+((?:[\w"'~/]|-\w|--\w|\.{1,2}/).*))?""")
        /** What a script gives a name to: a value, several at once, an object */
        val DEFINED = Regex("""\b(?:val|var|object)\s+(\([^)]*\)|\w+)""")
        val NAME = Regex("""\w+""")
        val BARE = Regex("""(help|quit|exit)(?:\(\s*([^()]*?)\s*\))?""")
    }
}

/**
 * The prompt: lines of script run in one interpreter, what one defines there for the next, with the whole script
 * API in scope as main.kts has it. Line editing and the history (`~/.vektor_history`) are JLine's.
 */
class Repl(private val options: Options, private var banner: Boolean = !options.quiet) {
    private val input = ReplInput()
    /** The interface, once it was shown: it comes back on the page it was left on */
    private var screen: HomeScreen? = null
    /** Whether the interface is to have the screen before the next line is read: at the start of a plain `vektor`, and after :ui */
    private var toInterface = false
    private var terminal: Terminal? = null
        set(value) { field = value; currentTerminal = value; terminalWidth = value?.width?.takeIf { it > 20 } }

    companion object {
        /** The prompt's terminal while one is open, for a pick made at it */
        @Volatile var currentTerminal: Terminal? = null
            internal set

        /** Whether a prompt is open at a terminal: what a command starts there stays, and the prompt comes back at once */
        val running: Boolean get() = currentTerminal != null

        /** The width of the prompt's terminal while one is open, for help laid out to it */
        @Volatile var terminalWidth: Int? = null
            private set
    }

    /** The prompt's commands, each with what it does */
    val help: List<Pair<String, String>> = listOf(
        ":ui" to "the interface",
        ":api [word]" to "the script's functions",
        ":load file.kts" to "runs a file here",
        ":env [name]" to "shows or changes the env",
        ":session" to "what is open",
        ":terminate x" to "closes a session, or all",
        ":served" to "what is serving; :served stop x stops one",
        ":graph x" to "a model's ONNX graph",
        ":config [x.jar]" to "package config; key=value sets a key",
        ":setup x.jar" to "asks for each config key",
        ":runs" to "recorded runs",
        ":docs" to "the learn book",
        ":reset" to "forgets what you defined",
        ":clear" to "clears the screen",
        ":quit" to "leaves, as Ctrl-D does",
        "session list" to "any command of vektor, without vektor before it; vektor --help lists them",
    )

    /** Reads lines until :quit or the end of input; the exit code */
    fun start(): Int {
        Logger.getLogger("org.jline").level = Level.OFF
        options.env?.let { useEnv(it) }
        // Standard input that is no terminal, a file or a pipe: its lines run as typed, with no prompt or banner, as python does
        if (System.console() == null) {
            generateSequence(::readLine).forEach { line -> if (!handleLine(line)) return Vektor.EXIT_OK }
            return Vektor.EXIT_OK
        }
        val terminal = TerminalBuilder.builder().system(true).build().also { this.terminal = it }
        val reader = LineReaderBuilder.builder().terminal(terminal)
            .variable(LineReader.HISTORY_FILE, System.getProperty("user.home").let { FormerName.or(File(it, ".vektor_history"), File(it, ".amie_history")) }.path)
            // No shell-style history expansion: "!!" is Kotlin's non-null assertion, not the last command
            .option(LineReader.Option.DISABLE_EVENT_EXPANSION, true)
            .build()
        toInterface = banner && HomeScreen.opensFirst && HomeScreen.fits(terminal)
        try {
            while (true) {
                if (toInterface) {
                    toInterface = false
                    if (!showInterface(terminal, reader)) break
                    continue
                }
                greet()
                val line = try {
                    reader.readLine(Style.accent(if (input.continuing) "... " else ">>> "))
                } catch (e: UserInterruptException) {
                    println("KeyboardInterrupt")
                    input.drop()
                    continue
                } catch (e: EndOfFileException) {
                    break
                }
                Output.clearBelow()
                if (!handleLine(line)) break
            }
        } finally {
            leaveNothing(terminal)
            terminal.close()
            this.terminal = null
        }
        return Vektor.EXIT_OK
    }

    /** The banner, before the first prompt */
    private fun greet() {
        if (banner) println(Banner.greeting())
        banner = false
    }

    /** The interface until it is left for the interpreter; false when it was left for good */
    private fun showInterface(terminal: Terminal, reader: LineReader): Boolean {
        val screen = screen ?: HomeScreen(terminal).also { screen = it }
        while (true) {
            when (val act = screen.show()) {
                is Act.Command -> {
                    println(Style.dim("$ vektor ${act.line}"))
                    runCommandLine(act.line)
                    println(Style.dim("\nPress a key to go back"))
                    if (screen.awaitKey() == Key.Named.END_OF_INPUT) return false
                }
                is Act.Type -> {
                    greet()
                    val line = act.line ?: return true
                    println(Style.accent(">>> ") + line)
                    reader.history.add(line)
                    return handleLine(line)
                }
                else -> return false
            }
        }
    }

    /** One line typed: run, kept for the rest of its block, or a command; false once it was :quit */
    fun handleLine(line: String): Boolean = when (val action = input.feed(line)) {
        ReplInput.Action.Nothing, ReplInput.Action.More -> true
        is ReplInput.Action.Run -> { runCode(action.code); true }
        is ReplInput.Action.Command -> runCommand(action.name, action.rest)
    }

    /** Runs [code] in the shared interpreter; Ctrl-C meanwhile stops it, as python's does, instead of ending the process */
    fun runCode(code: String) {
        val before = Signal.handle(Signal("INT")) { HeadlessVektor.interruptLines() }
        try {
            HeadlessVektor.runLine(code)
        } finally {
            Signal.handle(Signal("INT"), before)
        }
    }

    /** One of the prompt's own commands; false when it was :quit */
    fun runCommand(name: String, rest: String): Boolean {
        when (name) {
            "quit", "exit", "q" -> return false
            "help", "h", "?" -> println(Table.entries(help, proseWidth()))
            "api" -> describeApi(rest).forEach(::println)
            "env" -> if (rest.isNotEmpty()) useEnv(rest) else ScriptEnvironments.current?.let { env -> Output.withInternalShown { env.print() } } ?: println("env 'default'")
            "load" -> ScriptRun.readScript(rest)?.let { input.defines(it); runCode(it) }
            "session" -> listSessions().forEach(::println)
            "served" -> runCommandLine("served $rest")
            "graph" -> if (rest.isBlank()) System.err.println(Style.error("Missing: the model's name or its file, :graph x")) else runCommandLine("onnx view $rest")
            "docs" -> LearnBook.openInBrowser(LearnBook.writeToAmp())
            // Said as a line of code that fails is: the exception with its name
            "terminate" -> try { println(terminate(rest)) } catch (e: IllegalStateException) { System.err.println(Style.error("${e.javaClass.simpleName}: ${e.message}")) }
            "runs" -> HeadlessVektor.readRecentRuns().ifEmpty { listOf("No runs yet") }.forEach(::println)
            "clear" -> clearScreen()
            "ui" -> if (terminal?.let(HomeScreen::fits) == true) toInterface = true
                else System.err.println(Style.error("The interface needs a terminal of ${Home.LEAST_WIDTH} by ${Home.LEAST_HEIGHT} or larger"))
            "vektor" -> runCommandLine(rest)
            "config" -> config(rest)
            "setup" -> if (rest.isBlank()) System.err.println(Style.error("Missing: the jar's name, :setup x.jar")) else runCommandLine("package setup $rest")
            "reset" -> {
                input.reset()
                println(if (HeadlessVektor.reset()) "Forgotten: what the lines typed here defined" else "Nothing to forget: no line has run yet")
            }
            else -> System.err.println(Style.error("No command :$name; :help lists them"))
        }
        return true
    }

    /** `:config [x.jar] [key=value...]`: `vektor package config` at the prompt; `:config --help` its lines */
    private fun config(rest: String) {
        val words = CommandLine.split(rest)
        if ("--help" !in words && "-h" !in words) return runCommandLine("package config $rest")
        val lines = listOf(
            ":config" to "every jar of AMP/pluginDir with config files, and whether each is filled in",
            ":config x.jar" to "its config files: each key with its value under the hint the file gives, a secret hidden",
            ":config x.jar key=value..." to "sets the keys in the file that has them; a key no file has is refused unless --add",
            ":config x.jar key=value --all-jars" to "the same keys for every jar with a file of that name, as the Google packages share google.properties",
            ":config x.jar --file f --from path" to "copies a file in, such as a credentials JSON",
            ":config x.jar --edit" to "opens its files in \$VISUAL or \$EDITOR, else nano",
            ":setup x.jar" to "asks for each key at the terminal; Enter keeps a value, - empties it, and it offers values another jar already has",
            "packages.config(\"x.jar\")" to "in a script, the keys and values of its .properties files, file name to key to value",
            "packages.setConfig(\"x.jar\", \"k\" to \"v\")" to "in a script, sets keys in the file that has them; returns the keys no file has",
        )
        val column = lines.maxOf { it.first.length } + 2
        val pad = " ".repeat(column)
        println("The config files of a package jar live in ${File(AmpFolder.dir, "pluginDir/config").path}/<jar>/, written from its templates.\n")
        lines.forEach { (command, what) -> println(command.padEnd(column) + wrap(what, terminalWidth() - 1, pad, pad).removePrefix(pad)) }
    }

    /** `vektor model list` typed at the prompt: the command line as the shell would run it, in this process */
    private fun runCommandLine(line: String) {
        val parsed = CommandLine.parse(CommandLine.split(line))
        if (parsed.options.gpu || parsed.options.threads != null) println("--gpu and --threads can't change here; start vektor with them")
        when (parsed) {
            is Invocation.Command -> {
                if (parsed.options.amp != null) println("--amp can't change here; the AMP folder is ${AmpFolder.dir.path}")
                Commands.find(parsed.name)!!.run(parsed.args, parsed.options.copy(env = parsed.options.env ?: options.env))
            }
            is Invocation.Help -> println(parsed.command?.let(Commands::find)?.help ?: CommandLine.USAGE)
            is Invocation.Version -> println(Banner.versionLine)
            is Invocation.Usage -> System.err.println(Style.error(parsed.problem))
            is Invocation.Script -> {
                ScriptRun.passArguments(parsed.args)
                ScriptRun.runFile(parsed.file, parsed.options.env ?: options.env)
            }
            is Invocation.Code -> ScriptRun.runCode(parsed.code, parsed.options.env ?: options.env, "-c")
            is Invocation.Repl -> println("This is the prompt; :help lists its commands")
        }
    }

    /** Clears the screen the way the terminal does it; nothing when the lines come from a pipe */
    private fun clearScreen() {
        val t = terminal ?: return
        t.puts(InfoCmp.Capability.clear_screen)
        t.flush()
    }

    /** The terminal as `clear` leaves it, what scrolled off the screen too: no logo and none of the lines typed stay behind */
    internal fun leaveNothing(terminal: Terminal) {
        terminal.puts(InfoCmp.Capability.clear_screen)
        terminal.writer().print("\u001b[3J")
        terminal.flush()
    }

    /** The functions of the script API, one line each: the signature and what it does; [word] narrows them */
    fun describeApi(word: String): List<String> {
        val q = word.trim().lowercase()
        return SandboxApi.entries.filter { it.deprecated == null && (q.isEmpty() || q in it.name.lowercase() || q in it.description.lowercase()) }
            .map { "${it.signature}\n    ${Style.dim(it.description.take(200))}" }
            .ifEmpty { listOf("Nothing of the API has '$word' in its name or description") }
    }

    fun listSessions(): List<String> {
        val open = HeadlessVektor.listSessions()
        val here = if (open.isEmpty()) listOf("No open sessions here")
            else listOf("${open.size} open here:") + open.map { s -> "  ${s.owner} #${s.id} · ${s.kind}" + (s.scope?.let { " · $it" } ?: "") + (if (s.running) " · running" else "") }
        val others = LiveView.lines()
        return here + if (others.isEmpty()) emptyList() else listOf("In the other processes that use this AMP folder:") + others
    }

    fun terminate(what: String): String = when {
        what.isEmpty() -> ":terminate <name or #id>, or :terminate all; <pid>#<id> in another process; :session lists what is open"
        LiveView.names(what) -> LiveView.terminate(what)
        what.equals("all", ignoreCase = true) -> "${HeadlessVektor.terminateAll()} sessions closed"
        else -> HeadlessVektor.terminate(what).let { n -> if (n == 0) "No open session is named '$what'; :session lists them" else "$n session${if (n == 1) "" else "s"} closed" }
    }

    // The lines run in the env sourced last: sourced here with nothing new, so group("x") finds the env's groups
    private fun useEnv(name: String) {
        ScriptEnvironments.open(name).source(EnvPlan(name, DEFAULT_PROFILE, emptyList()))
        println("env '$name'")
    }
}
