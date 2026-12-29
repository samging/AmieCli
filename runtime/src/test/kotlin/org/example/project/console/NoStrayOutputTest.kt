package org.example.project.console

import org.example.project.components.terminal.conversion.TaskProgress
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.ResponseDto
import org.example.project.components.terminal.window.controller.console.headlessConsole
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** What the engine says is a console line, never a print of its own: a script's terminal shows what the script asked for */
class NoStrayOutputTest {
    private fun linesOf(block: () -> Unit): List<ResponseDto> {
        val lines = CopyOnWriteArrayList<ResponseDto>()
        val before = headlessConsole
        headlessConsole = { lines += it }
        try {
            block()
        } finally {
            headlessConsole = before
        }
        return lines
    }

    @Test
    fun `no source of the engine prints past the console`() {
        val root = File("src/main/kotlin").takeIf { it.isDirectory } ?: File("runtime/src/main/kotlin")
        // Programs of their own, with a main(): what they print is their answer
        val programs = setOf("ExportCommand.kt", "BundleRunner.kt")
        // A member's own print(), as sessions.print(), has a receiver or its fun before it
        val print = Regex("""(?<![\w."$])(println|print)\(|System\.(out|err)\b|\.printStackTrace\(|\.inheritIO\(|Redirect\.INHERIT""")
        val stray = root.walkTopDown().filter { it.extension == "kt" && it.name !in programs }.flatMap { file ->
            var raw = false
            file.readLines().withIndex().filter { (_, line) ->
                val text = line.trim()
                val inRaw = raw
                if (line.split("\"\"\"").size % 2 == 0) raw = !raw
                !inRaw && !text.startsWith("*") && !text.startsWith("/*") && !text.startsWith("|") && "fun print(" !in text &&
                    print.containsMatchIn(text.substringBefore(" // ").removePrefix("//").replace(Regex(""""(\\.|[^"\\])*""""), "\"\"")) && !text.startsWith("//")
            }.map { (at, line) -> "${file.name}:${at + 1} ${line.trim().take(120)}" }
        }.toList()
        assertEquals(emptyList(), stray, "say it with logInternal")
    }

    @Test
    fun `a long task's steps are console lines a script's user sees`() {
        val lines = linesOf {
            assertEquals(7, TaskProgress.track("converting x", listOf("export", "lower")) { step -> step(0); step(1); 7 })
        }
        assertEquals(listOf("converting x: 1/2 export", "converting x: 2/2 lower"), lines.map { it.message }.take(2))
        assertTrue(lines.last().message!!.startsWith("converting x: done in "), lines.last().message)
        assertTrue(lines.all { it.level == LogLevel.INFO })
    }

    @Test
    fun `a step that takes long is said again with its time, and no more once it failed`() {
        var failed = 0.0
        val lines = linesOf {
            val begun = System.nanoTime()
            runCatching { TaskProgress.track("loading x", listOf("reading"), againEvery = 40) { step -> step(0); Thread.sleep(200); error("no") } }
            failed = (System.nanoTime() - begun) / 1e9
            Thread.sleep(120)
        }.map { it.message!! }
        assertEquals("loading x: reading", lines.first())
        assertTrue(lines.drop(1).isNotEmpty() && lines.drop(1).all { it.startsWith("loading x: reading, 0.") && it.endsWith(" s so far") }, "$lines")
        val last = lines.last().substringAfter("reading, ").substringBefore(" s").toDouble()
        assertTrue(last <= failed + 0.06, "said after it failed at $failed s: $lines")
    }
}
