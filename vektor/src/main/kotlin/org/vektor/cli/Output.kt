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

import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.ResponseDto
import org.example.project.components.terminal.window.controller.script.HeadlessVektor

/**
 * Where the console's lines go: standard output, the errors on standard error, as a bundle's runner has it. The
 * internal level (the env sourcing, a build's phases, what a run used) is left out unless -v was given or a command
 * asks for it, since a model's metrics and a package's test report are said at that level; every level goes to
 * AMP/logs.txt regardless.
 */
object Output {
    @Volatile var verbose = false

    /**
     * The jar vektor runs from and when it was written, as this process found it. The script compiler reads it again by
     * its path on every run, so an install while a session is open breaks that session's next line with a message
     * about buffer positions; [print] then says to start vektor again.
     */
    private val ownJar: Pair<java.io.File, Long>? = runCatching {
        java.io.File(Output::class.java.protectionDomain.codeSource.location.toURI()).takeIf { it.isFile }?.let { it to it.lastModified() }
    }.getOrNull()
    @Volatile private var toldReinstalled = false

    /** Whether vektor was installed again since this process started */
    fun reinstalled(): Boolean = ownJar?.let { (file, at) -> !file.isFile || file.lastModified() != at } ?: false

    /** The lines said while the interface has the screen, the last [MOST_HELD] of them; null when it hasn't */
    private var held: ArrayDeque<ResponseDto>? = null
    private const val MOST_HELD = 2_000

    /** Keeps the console's lines back from now on: the interface has the screen */
    @Synchronized
    fun hold() {
        if (held == null) held = ArrayDeque()
    }

    /** Prints what was kept back since [hold], and every line at once again */
    @Synchronized
    fun release() {
        val lines = held ?: return
        held = null
        lines.forEach(::print)
    }

    /** Erases the line from the cursor on and every line below it */
    const val CLEAR_BELOW = "\u001b[J"

    /**
     * Clears what another program left on the screen from the cursor on, before something is printed there: a line erases only
     * as much of an old one as it is long, so the frame of a program that was there before stood beside and under a model's
     * metrics. Nothing where the output is no terminal
     */
    fun clearBelow(out: java.io.PrintStream = System.out, atTerminal: Boolean = System.console() != null && System.getenv("TERM") != "dumb") {
        if (!atTerminal) return
        out.print(CLEAR_BELOW)
        out.flush()
    }

    /** Takes the console over, and with [takeNative] what the native libraries write to standard error; before the first line that logs */
    fun install(verbose: Boolean, takeNative: Boolean = false) {
        this.verbose = verbose
        // The engine's loggers are for the log file; standard error is for what went wrong in the script
        System.setProperty("org.slf4j.simpleLogger.log.CodingSandbox", "off")
        // The log file's own trouble; read back by NativeOutput it would be written to that file, and fail, again
        System.setProperty("org.slf4j.simpleLogger.log.TerminalWindow", "off")
        if (System.getProperty("org.slf4j.simpleLogger.defaultLogLevel") == null) System.setProperty("org.slf4j.simpleLogger.defaultLogLevel", "warn")
        System.setProperty("org.slf4j.simpleLogger.log.ai.djl", "error")
        // Before the engine's first logger, which settles where all of them write
        if (takeNative) NativeOutput.install()
        HeadlessVektor.useConsole(::print)
    }

    @Synchronized
    fun print(line: ResponseDto) {
        if (line.level == LogLevel.INTERNAL && !verbose) return
        held?.let {
            if (it.size == MOST_HELD) it.removeFirst()
            it += line
            return
        }
        val out = if (line.level == LogLevel.ERROR) System.err else System.out
        val text = line.message ?: ""
        out.println(when (line.level) {
            LogLevel.ERROR -> Style.error(text)
            LogLevel.INTERNAL -> Style.dim(text)
            else -> text
        })
        if (line.level == LogLevel.ERROR && !toldReinstalled && reinstalled()) {
            toldReinstalled = true
            out.println(Style.error("vektor was installed again while this session was open, so it can't read its own classes any more. Leave with :quit and start vektor again."))
        }
        out.flush()
    }

    /** Runs [block] with the internal lines shown, for a command whose answer is said at that level */
    fun <T> withInternalShown(block: () -> T): T {
        val before = verbose
        verbose = true
        try {
            return block()
        } finally {
            verbose = before
        }
    }
}

/** The terminal's width in columns: the prompt's terminal when vektor runs at it, else the one it was started in, else COLUMNS, else 100 */
fun terminalWidth(): Int = Repl.terminalWidth ?: startedIn ?: System.getenv("COLUMNS")?.toIntOrNull()?.takeIf { it > 20 } ?: 100

/** The width prose is wrapped to: a line longer than [MOST_PROSE] is hard to read, however wide the window */
fun proseWidth(): Int = (terminalWidth() - 1).coerceAtMost(MOST_PROSE)
private const val MOST_PROSE = 100

/** The width of the terminal a command line was started in, asked once; null when there is none */
private val startedIn: Int? by lazy {
    if (!Style.enabled) null
    else runCatching { org.jline.terminal.TerminalBuilder.builder().system(true).dumb(false).build().use { it.width } }.getOrNull()?.takeIf { it > 20 }
}

/**
 * [text] in lines no longer than [width], broken at spaces: the first line opens with [first], every other with
 * [indent]; a word longer than a line stands alone. Lines [text] already has are kept.
 */
fun wrap(text: String, width: Int, indent: String = "", first: String = indent): String = text.lines().joinToString("\n") { paragraph ->
    val lines = mutableListOf<String>()
    var line = StringBuilder(first)
    var empty = true
    paragraph.split(' ').filter { it.isNotEmpty() }.forEach { word ->
        if (!empty && line.length + 1 + word.length > width) {
            lines += line.toString()
            line = StringBuilder(indent)
            empty = true
        }
        if (!empty) line.append(' ')
        line.append(word)
        empty = false
    }
    lines += line.toString()
    lines.joinToString("\n")
}

/** A path as it is typed at the shell: a space or another character the shell reads is escaped, so the line can be pasted back */
val java.io.File.shown: String get() = shownPath(path, java.io.File.separatorChar == '\\')

/** Windows' shells take a path in quotes: a backslash there is part of it, and escapes nothing */
internal fun shownPath(path: String, onWindows: Boolean): String =
    if (onWindows) if (path.any { it in " &()^;,='`$" }) "\"$path\"" else path
    else path.replace(Regex("""[ '"$&;()|<>*?\[\]!#~`\\]""")) { "\\" + it.value }
