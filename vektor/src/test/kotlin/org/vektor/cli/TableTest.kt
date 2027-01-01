package org.vektor.cli

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** A list's rows in columns, at a terminal and in a pipe, and the interface's pages with columns */
class TableTest {
    private val titles = listOf("Name", "Kind", "Origin", "File")
    private val rows = listOf(listOf("sst2", "onnx", "", "/a/long/folder/of/models/model_quantized.onnx"), listOf("greetings", "intent", "", "/x/model.onnx"))

    @Test
    fun `a pipe gets every cell whole and no titles`() {
        assertEquals(listOf("sst2       onnx      /a/long/folder/of/models/model_quantized.onnx", "greetings  intent    /x/model.onnx"), Table(titles, rows).lines(styled = false, width = 30))
    }

    @Test
    fun `a terminal gets the titles, no empty column and no row past its edge`() {
        for (width in listOf(45, 60, 200)) {
            val lines = Table(titles, rows).lines(styled = true, width = width)
            assertEquals(3, lines.size)
            assertTrue(lines.first().startsWith("Name") && "Origin" !in lines.first(), lines.first())
            assertTrue(lines.all { it.length < width }, lines.joinToString("\n"))
        }
        assertTrue("File" !in Table(titles, rows).lines(styled = true, width = 45).first(), "a path that would be cut is left out")
        assertEquals(emptyList(), Table(titles, emptyList()).lines(styled = true, width = 80))
    }

    @Test
    fun `a path keeps its end, other text its start`() {
        assertEquals("…el.onnx", Table.cut("/models/model.onnx", 8))
        assertEquals("a descr…", Table.cut("a description", 8))
        assertEquals("short", Table.cut("short", 8))
    }

    private val page = Page("Models", (1..40).map { Item("m$it", "model$it", cells = listOf("onnx", if (it == 1) "checked" else "")) }, columns = listOf("Name", "Kind", "Check"))

    @Test
    fun `a page with columns has its headings, its place in the list and the mouse on the right line`() {
        for (width in listOf(60, 96, 200)) {
            val home = Home(listOf(page)).apply { open("Models") }
            val drawn = home.draw(width, 24).plain()
            val head = drawn.first { "Name" in it }
            val first = drawn[drawn.indexOf(head) + 1]
            assertEquals(head.indexOf("Kind"), first.indexOf("onnx"))
            assertEquals(head.indexOf("Check"), first.indexOf("checked"))
            home.press(Key.Moved(5, drawn.indexOfFirst { "model3 " in it }))
            assertEquals("m3", home.selected?.key)
            home.press(Key.Named.END)
            assertTrue(home.draw(width, 24).plain().any { "model40" in it })
        }
        assertTrue(Home(listOf(page)).apply { open("Models") }.draw(120, 24).plain().last().contains("1 of 40"))
    }

    @Test
    fun `the help lists every command once, no line past the width`() {
        val help = CommandLine.USAGE
        for (c in Commands.all) assertEquals(1, help.lines().count { it.startsWith("  ${c.name} ") }, c.name)
        assertTrue(help.lines().all { it.length <= 110 }, help.lines().maxBy { it.length })
    }

    @Test
    fun `a state is never cut for a long name, and a column of paths goes before it is cut`() {
        val long = Page("Models", listOf(Item("a", "a-name-that-is-much-longer-than-the-others-are", mark = "✓" to Ink.GREEN, cells = listOf("safetensors", "Safetensors", "checked", "owner/some-long-repo-name"))), columns = listOf("Name", "Kind", "Version", "Check", "From"))
        for (width in listOf(80, 100, 120)) assertTrue(Home(listOf(long)).apply { open("Models") }.draw(width, 24).plain().first { "a-name" in it }.let { "check…" !in it && ("checked" in it || "Check" !in it) }, "$width")
        assertTrue(Home(listOf(long)).apply { open("Models") }.draw(60, 24).plain().any { "✓ a-name" in it })
        val listed = Table(listOf("Name", "Check", "File"), listOf(listOf("m", "checked", "/a/very/long/path/to/a/model/file.onnx")))
        assertTrue("File" !in listed.lines(styled = true, width = 30).first() && "File" in listed.lines(styled = true, width = 80).first())
    }

    @Test
    fun `the line chosen is told by more than its color`() {
        assertTrue(Home(listOf(page)).apply { open("Models") }.draw(100, 24).plain().first { "model1 " in it && "onnx" in it }.contains("› "))
    }

    @Test
    fun `an empty page says what fills it`() {
        val drawn = Home(listOf(Page("Models", emptyList(), "No models yet.", starts = listOf("vektor hf import owner/name" to "brings one in")))).apply { open("Models") }.draw(100, 24).plain().joinToString("\n")
        assertTrue("No models yet." in drawn && "vektor hf import owner/name" in drawn)
    }
}
