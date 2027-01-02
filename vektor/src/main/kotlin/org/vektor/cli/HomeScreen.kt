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
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.util.SystemStats
import org.jline.terminal.Attributes
import org.jline.terminal.Terminal
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/**
 * [Home] on a terminal: its alternate screen, raw keys and the mouse while it is shown, and everything as it was once
 * it is left. What the pages show is read on a thread of its own, there only while the interface is, since another
 * process may take its time to answer.
 */
class HomeScreen(private val terminal: Terminal) {
    private val keys = KeyReader { wait -> terminal.reader().read(wait) }
    private val home = Home(listOf("Sessions", ServingPage.TITLE, "Models", "Groups", "Packages", Home.RESOURCES).map { Page(it, emptyList(), LOADING, stays = it == "Models", live = "open".takeIf { _ -> it == "Sessions" || it == ServingPage.TITLE }) } + HomePages.interpreter(), HomePages::about) { closing(it) }

    /** The pages as last read, by their place; what the reading thread says when it closed something */
    @Volatile private var fresh: Map<Int, Page> = emptyMap()
    @Volatile private var news: String? = null
    @Volatile private var onResources = false
    @Volatile private var resized = false
    /** Whether a click was the last thing done: the mouse may have sent more by the time it is told to stop */
    private var clicked = false
    /** The heap in use after the last [giveBack]; the reading thread's own */
    private var settled = 0L
    private var worker: ScheduledExecutorService? = null

    /** Shows the interface until something in it leaves it: what to do then, [Act.Back] to leave vektor */
    fun show(): Act {
        val saved = enterRaw()
        val before = terminal.handle(Terminal.Signal.WINCH) { resized = true }
        val restore = Thread { print(LEAVE) }
        // A process told to stop while the interface is up still gives the terminal back
        Runtime.getRuntime().addShutdownHook(restore)
        Output.hold()
        print(ENTER)
        startReading()
        try {
            return loop()
        } finally {
            worker?.shutdownNow()
            print(LEAVE)
            if (clicked) while (keys.next(SETTLE_MS) != null) Unit
            Output.release()
            runCatching { Runtime.getRuntime().removeShutdownHook(restore) }
            terminal.handle(Terminal.Signal.WINCH, before)
            terminal.attributes = saved
        }
    }

    /** Waits for one key on the plain screen */
    fun awaitKey(): Key {
        val saved = enterRaw()
        try {
            while (true) keys.next(LOOK_MS)?.takeIf { it is Key.Text || it is Key.Named }?.let { return it }
        } finally {
            terminal.attributes = saved
        }
    }

    private fun loop(): Act {
        var shown = fresh
        var drawnAt = 0L
        var changed = true
        while (true) {
            if (fresh !== shown) { shown = fresh; home.pages = home.pages.mapIndexed { i, p -> shown[i] ?: p }; changed = true }
            news?.let { news = null; home.said = it; changed = true }
            if (resized) { resized = false; changed = true }
            // Drawn again now and then with nothing changed too: a script in the background may have printed over it
            if (changed || System.nanoTime() - drawnAt > REDRAW_NANOS) { draw(); drawnAt = System.nanoTime(); changed = false }
            var key = keys.next(LOOK_MS) ?: continue
            // A moving mouse sends more places than can be drawn: only the last of those waiting counts
            while (key is Key.Moved && terminal.reader().peek(1) >= 0) {
                val next = keys.next(1) ?: break
                if (next !is Key.Moved) home.press(key)
                key = next
            }
            clicked = key is Key.Clicked
            if (key == Key.Named.REFRESH) { worker?.execute(::readFolder); home.said = "Reading…" }
            else home.press(key)?.let { return it }
            val resources = home.page == Home.RESOURCES
            if (resources && !onResources) { onResources = true; worker?.execute(::readLive) }
            onResources = resources
            changed = true
        }
    }

    private fun draw() {
        val frame = home.draw(terminal.width, terminal.height)
        val text = StringBuilder(BEGIN)
        for (y in 0 until frame.height) text.append("\u001b[").append(y + 1).append(";1H").append(frame.row(y))
        print(text.append(END).toString())
    }

    private fun startReading() {
        worker = Executors.newSingleThreadScheduledExecutor { Thread(it, "vektor-interface").apply { isDaemon = true } }.apply {
            scheduleWithFixedDelay({ runCatching(::readLive) }, 0, LIVE_MS, TimeUnit.MILLISECONDS)
            execute(::readFolder)
        }
    }

    /** What changes by itself: the sessions, and the machine's figures while their page is open, since they cost a process each reading */
    private fun readLive() {
        val here = LiveSessions.here()
        val others = LiveSessions.others()
        fresh = fresh + (SESSIONS to HomePages.sessions(here, others))
        fresh = fresh + (SERVING to ServingPage.page(ServedCommand.all()))
        if (onResources) fresh = fresh + (RESOURCES to HomePages.resources(SystemStats.read(), here, others))
        giveBack()
    }

    /**
     * The heap collected once it grew by [GROWN]: what reading the pages leaves is garbage, which the JVM would keep as
     * resident memory (50 MB of it with 87 models, growing while the interface stands open) until the heap is full
     */
    private fun giveBack() {
        fun used() = Runtime.getRuntime().let { it.totalMemory() - it.freeMemory() }
        if (used() < settled + GROWN) return
        System.gc()
        settled = used()
    }

    /** What the AMP folder holds: read when the interface comes up, and on Ctrl-R */
    private fun readFolder() {
        fun page(at: Int, title: String, read: () -> Page) {
            fresh = fresh + (at to runCatching(read).getOrElse { Page(title, emptyList(), "Could not be read: ${it.message ?: it.javaClass.simpleName}") })
        }
        page(MODELS, "Models") { HomePages.models(ModelsCommand.models()) }
        page(GROUPS, "Groups", HomePages::groups)
        page(PACKAGES, "Packages", HomePages::packages)
        giveBack()
    }

    private fun closing(act: Act.Close) {
        worker?.execute {
            val asked = runCatching {
                if (act.pid != null && act.what.startsWith(ServingPage.CLOSES)) LiveSessions.unserve(act.pid, act.what.removePrefix(ServingPage.CLOSES))
                else if (act.pid != null) LiveSessions.terminate(act.pid, act.what)
                else if (act.what == "all") HeadlessVektor.terminateAll()
                else HeadlessVektor.terminate(act.what)
            }
            news = when (asked.getOrNull()) {
                null -> (asked.exceptionOrNull() as? IllegalStateException)?.message ?: "${act.name}: process ${act.pid ?: "here"} did not answer"
                0 -> "${act.name} was closed already"
                else -> "Closed ${act.name}"
            }
            runCatching(::readLive)
        }
    }

    // Ctrl-C comes as a key too: here it is no signal to the process
    private fun enterRaw(): Attributes = terminal.enterRawMode().also {
        terminal.attributes = terminal.attributes.apply { setLocalFlag(Attributes.LocalFlag.ISIG, false) }
    }

    private fun print(text: String) {
        terminal.writer().print(text)
        terminal.flush()
    }

    companion object {
        private const val SESSIONS = 0
        private const val SERVING = 1
        private const val MODELS = 2
        private const val GROUPS = 3
        private const val PACKAGES = 4
        private const val RESOURCES = 5
        private const val LOADING = "Reading…"
        private const val LOOK_MS = 200L
        private const val GROWN = 24L shl 20
        private const val SETTLE_MS = 60L
        private const val LIVE_MS = 2_000L
        private const val REDRAW_NANOS = 2_000_000_000L

        // The alternate screen, no cursor, the mouse wherever it goes with its place in the SGR form; and all of it undone, with what
        // the screen before it still had under the cursor cleared
        private const val ENTER = "\u001b[?1049h\u001b[?25l\u001b[?1000h\u001b[?1002h\u001b[?1003h\u001b[?1006h"
        private const val LEAVE = "\u001b[?1006l\u001b[?1003l\u001b[?1002l\u001b[?1000l\u001b[?25h\u001b[?1049l" + Output.CLEAR_BELOW

        // A frame shown whole, on terminals that know how
        private const val BEGIN = "\u001b[?2026h"
        private const val END = "\u001b[?2026l"

        /** Whether [terminal] can show the interface: large enough, and not a dumb one */
        fun fits(terminal: Terminal): Boolean = terminal.width >= Home.LEAST_WIDTH && terminal.height >= Home.LEAST_HEIGHT && !terminal.type.startsWith("dumb")

        /** Whether a plain `vektor` opens with it: VEKTOR_UI=off in the environment keeps the bare prompt */
        val opensFirst: Boolean get() = !FormerName.env("UI").equals("off", ignoreCase = true)
    }
}
