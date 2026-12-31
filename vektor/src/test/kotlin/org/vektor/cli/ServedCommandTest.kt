package org.vektor.cli

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import org.example.project.components.terminal.window.controller.runtime.Served

class ServedCommandTest {
    private fun found(kind: String, name: String, pid: Long?, running: Boolean = true, locked: Boolean = false, note: String? = null) =
        ServedCommand.Found(Served.Entry(kind, name, "m-$name", "http://127.0.0.1:1/$name", takes = listOf("text"), kept = if (kind == Served.ADAPTER) listOf("old") else emptyList(), requests = 3, note = note, locked = locked), pid, "vektor run x.kts", running)

    private val all = listOf(
        found(Served.MODEL, "app", 10), found(Served.ADAPTER, "app", 11, note = "runs on ONNX Runtime"),
        found(Served.ADAPTER, "two", 11), found(Served.ADAPTER, "two", 12, locked = true), found(Served.ADAPTER, "saved", null, running = false),
    )

    @Test
    fun `a name, its kind or its process says which`() {
        assertEquals(2, ServedCommand.named("app", all).size)
        assertEquals(listOf(11L), ServedCommand.named("adapter:app", all).map { it.pid })
        assertEquals(listOf(12L), ServedCommand.named("12:two", all).map { it.pid })
        assertEquals(listOf(12L), ServedCommand.named("12:adapter:two", all).map { it.pid })
        for (none in listOf("12:app", "nothing", "model:two", "")) assertEquals(emptyList(), ServedCommand.named(none, all), none)
    }

    @Test
    fun `the table lines up and says what runs`() {
        val lines = ServedCommand.lines(all)
        val url = lines.first().indexOf("URL")
        assertTrue(lines.drop(1).take(all.size).all { it.substring(url).startsWith("http://") }, lines.joinToString("\n"))
        assertTrue("(old kept)" in lines[2] && "pid 11" in lines[2])
        assertTrue(lines[4].endsWith("(needs its key)"))
        assertTrue("not running" in lines[5])
        assertEquals("app: m-app runs on ONNX Runtime", lines.last())
        assertFalse(ServedCommand.lines(emptyList()).single().contains("KIND"))
    }

    @Test
    fun `what the command line can't mean is a usage error`() {
        for (args in listOf(listOf("stop"), listOf("graph"), listOf("nothing"), listOf("list", "--what=1"))) assertEquals(Vektor.EXIT_USAGE, ServedCommand.run(args, Options()), args.toString())
    }
}
