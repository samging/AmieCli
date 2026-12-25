package org.example.project.robustness

import org.example.project.components.terminal.window.controller.console.MemoryWatch
import org.example.project.components.terminal.window.controller.script.*
import org.example.project.getDirectory
import java.io.File
import java.util.concurrent.TimeUnit
import kotlin.test.*

/** What is done when memory runs short, with readings the test makes up; and a script in an AMP folder nobody has used */
class MemoryWatchTest {
    private val reading = TemplateRuns.freeMemory
    private val kept = listOf(MemoryWatch.intervalMs, MemoryWatch.endWaitMs, MemoryWatch.calmMs)
    private val checks = MemoryWatch.checks
    private val stamp = System.nanoTime()

    @AfterTest fun back() {
        TemplateRuns.cancelAll()
        until { !MemoryWatch.watching }
        TemplateRuns.freeMemory = reading
        MemoryWatch.intervalMs = kept[0]; MemoryWatch.endWaitMs = kept[1]; MemoryWatch.calmMs = kept[2]; MemoryWatch.checks = checks
        ScriptTemplates.list().filter { "$stamp" in it.name }.forEach { ScriptTemplates.delete(it.id) }
    }

    private fun until(seconds: Long = 30, done: () -> Boolean): Boolean {
        val end = System.nanoTime() + TimeUnit.SECONDS.toNanos(seconds)
        while (!done()) { if (System.nanoTime() > end) return false; Thread.sleep(5) }
        return true
    }

    private fun waiting(which: String): TemplateRun {
        ScriptTemplates.save("$which $stamp", "while (true) { val line = input() ?: break }")
        return TemplateRuns.start("$which $stamp")
    }

    @Test
    fun `the newest template is stopped first, and the others go on once there is room`() {
        MemoryWatch.intervalMs = 10; MemoryWatch.checks = 2; MemoryWatch.calmMs = 50
        val plenty = FreeMemory(Long.MAX_VALUE)
        TemplateRuns.freeMemory = { plenty }
        val old = waiting("old")
        val new = waiting("new")
        MemoryWatch.ensureRunning()
        // Short only until the first one was stopped
        TemplateRuns.freeMemory = { if (new.state.running) FreeMemory(1) else plenty }
        assertTrue(until { !new.state.running }, "the newest is stopped")
        assertEquals("cancelled", new.state.name)
        Thread.sleep(150)
        assertTrue(old.state.running, "the older one goes on")
        old.cancel()
        assertTrue(until { !old.state.running })
        assertTrue(until { !MemoryWatch.watching }, "the watch ends with the last template, no thread is left")
    }

    @Test
    fun `a dip that the collector clears stops nobody`() {
        MemoryWatch.intervalMs = 10; MemoryWatch.checks = 2; MemoryWatch.calmMs = 20
        val settledAsked = java.util.concurrent.atomic.AtomicInteger()
        TemplateRuns.freeMemory = { FreeMemory(Long.MAX_VALUE) }
        val run = waiting("calm")
        MemoryWatch.ensureRunning()
        TemplateRuns.freeMemory = { settled -> if (settled) { settledAsked.incrementAndGet(); FreeMemory(Long.MAX_VALUE, 1) } else FreeMemory(1, 1) }
        assertTrue(until { settledAsked.get() >= 2 })
        assertTrue(run.state.running)
        // Little RAM alone frees idle sessions, never a template
        TemplateRuns.freeMemory = { FreeMemory(Long.MAX_VALUE, 1) }
        Thread.sleep(100)
        assertTrue(run.state.running)
    }

    @Test
    fun `the first script of a new AMP folder runs`() {
        val plugins = File(getDirectory().toString(), "pluginDir")
        val aside = File(plugins.path + "-$stamp")
        val had = plugins.renameTo(aside)
        try {
            assertNull(ScriptRunner.run("log(\"first\")"))
        } finally {
            if (had) { plugins.deleteRecursively(); assertTrue(aside.renameTo(plugins)) }
        }
    }
}
