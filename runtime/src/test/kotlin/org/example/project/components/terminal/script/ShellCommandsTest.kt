package org.example.project.components.terminal.script

import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import org.example.project.components.terminal.window.controller.script.*
import org.example.project.components.terminal.window.controller.LogLevel
import java.io.File
import kotlin.concurrent.thread
import kotlin.test.*

/** What shell() and shellScript() run, print, keep and stop */
class ShellCommandsTest {
    private val dir = kotlin.io.path.createTempDirectory("shell dir").toFile()
    private val said = java.util.Collections.synchronizedList(ArrayList<Pair<String, LogLevel>>())
    @AfterTest fun stop() { dir.deleteRecursively() }

    private fun shell(command: String, timeout: Int = 30, folder: String? = dir.path, env: Map<String, String> = emptyMap()) =
        ShellCommands.shell(command, folder, timeout, env) { text, level -> said += text to level }
    private fun script(path: String, vararg args: String) = ShellCommands.script(path, args.toList(), dir.path, 30, emptyMap()) { text, level -> said += text to level }

    private val windows = System.getProperty("os.name").startsWith("Windows")

    @Test
    fun aCommandsOutputItsErrorsAndItsExit() {
        assumeFalse(windows)
        val done = shell("echo one; echo two; echo wrong >&2; pwd; echo \$MINE", env = mapOf("MINE" to "yes"))
        assertTrue(done.ok)
        assertEquals(listOf("one", "two", dir.canonicalPath, "yes"), done.lines)
        assertEquals("wrong", done.err)
        assertEquals("", done.failure)
        assertTrue(said.any { it.first.contains("two") })
        val failed = shell("echo why >&2; exit 3")
        assertEquals(3, failed.exit)
        assertEquals("${failed.command} exited with 3\nwhy", failed.failure)
        var patched = ""
        failed.patchBy { patched = it }; done.patchBy { fail("nothing to patch") }
        assertEquals(failed.failure, patched)
        assertTrue(said.any { "exit 3" in it.first && it.second == LogLevel.ERROR })
    }

    @Test
    fun aCommandPastItsTimeIsStoppedWithWhatItStarted() {
        assumeFalse(windows)
        val begun = System.nanoTime()
        // A login shell alone takes over a second to start on a build machine
        val late = shell("echo begun; sleep 30 & sleep 30; echo never", timeout = 4)
        assertTrue(late.timedOut && !late.ok && (System.nanoTime() - begun) / 1e9 < 10)
        assertEquals("begun", late.out)
        assertTrue("timed out" in late.failure)
    }

    @Test
    fun anInterruptStopsItAndStaysSet() {
        var result: ShellResult? = null
        var interrupted = false
        val runner = thread { result = shell("sleep 30"); interrupted = Thread.interrupted() }
        Thread.sleep(400)
        runner.interrupt()
        runner.join(10_000)
        assertTrue(result!!.cancelled && interrupted)
        result.patchBy { fail("a stop is nothing to patch") }
    }

    @Test
    fun aLongOutputIsKeptWholeAndShownInPart() {
        assumeFalse(windows)
        val long = shell("i=0; while [ \$i -lt 1500 ]; do echo line \$i; i=\$((i+1)); done")
        assertEquals(1500, long.lines.size)
        assertTrue(said.any { "500 more lines not shown" in it.first }, said.last().toString())
    }

    @Test
    fun aScriptFileGetsItsArgumentsAsTheyAre() {
        assumeFalse(windows)
        File(dir, "a b.sh").writeText("for a in \"\$@\"; do echo \"[\$a]\"; done\n")
        assertEquals(listOf("[one two]", "[it's]", "[\$HOME]"), script("a b.sh", "one two", "it's", "\$HOME").lines)
        assertEquals("no file", script("gone.sh").let { assertFalse(it.ok); it.err.take(7) })
        assertFalse(shell("ls", folder = File(dir, "gone").path).ok)
    }

    @Test
    fun theCommandLineOfEachSystem() {
        assertEquals(listOf("cmd", "/c", "dir"), ShellCommands.shellCommand("dir", "/bin/zsh", onWindows = true))
        assertEquals(listOf("/bin/sh", "-c", "ls"), ShellCommands.shellCommand("ls", null, onWindows = false))
        assertEquals(listOf("/bin/zsh", "-lc", "ls"), ShellCommands.shellCommand("ls", "/bin/zsh", onWindows = false))
        val file = File(dir, "x.sh").apply { writeText("") }
        assertEquals(listOf("cmd", "/c", file.path, "a"), ShellCommands.scriptCommand(file, listOf("a"), null, onWindows = true))
        val batch = File(dir, "x.BAT").apply { writeText("") }
        assertEquals(listOf(batch.path, "a"), ShellCommands.scriptCommand(batch, listOf("a"), null, onWindows = true))
        // On Windows every file is executable, so what the others do can't be seen there
        if (!windows) assertEquals(listOf("/bin/sh", file.path, "a"), ShellCommands.scriptCommand(file, listOf("a"), "", onWindows = false))
        file.setExecutable(true)
        assertEquals(listOf(file.path), ShellCommands.scriptCommand(file, emptyList(), "/bin/zsh", onWindows = false))
        assertEquals(File(System.getProperty("user.home"), "x/y"), ShellCommands.locate("~/x/y"))
        assertEquals(File(dir, "x"), ShellCommands.locate("x", dir))
    }

    @Test
    fun cmdRunsThemOnWindows() {
        assumeTrue(windows)
        val done = shell("echo one& echo two& cd& echo %MINE%& echo wrong 1>&2", env = mapOf("MINE" to "yes"))
        assertEquals(listOf("one", "two", dir.canonicalPath.lowercase(), "yes"), done.lines.map { if (it.contains(':')) File(it).canonicalPath.lowercase() else it })
        assertEquals("wrong", done.err.trim())
        assertEquals(3, shell("exit 3").exit)
        val begun = System.nanoTime()
        val late = shell("echo begun& ping -n 30 127.0.0.1 >nul& echo never", timeout = 1)
        assertTrue(late.timedOut && (System.nanoTime() - begun) / 1e9 < 10)
        assertEquals("begun", late.out)
        assertEquals(1500, shell("for /L %i in (1,1,1500) do @echo line %i").lines.size)
        File(dir, "a b.bat").writeText("@echo off\r\necho [%~1]\r\necho [%~2]\r\n")
        assertEquals(listOf("[one two]", "[it's]"), script("a b.bat", "one two", "it's").lines)
    }
}
