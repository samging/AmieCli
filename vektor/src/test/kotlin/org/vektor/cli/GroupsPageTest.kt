package org.vektor.cli

import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.window.controller.modules.ModelGroup
import java.io.File
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The Groups page: the merged graphs beside the groups of models asked together */
class GroupsPageTest {
    private val dir = kotlin.io.path.createTempDirectory("groups page").toFile()
    private val left = File(dir, "a.onnx").apply { writeText("graph") }
    private val both = File(dir, "both.onnx")
    private val page = HomePages.groups(
        listOf(ModelGroup("weather", listOf("intents", "places")), ModelGroup("none")),
        listOf(MergedGraphs.Merged("both", both, "chain", listOf(MergedGraphs.Part("a", left), MergedGraphs.Part("b", File(dir, "gone.onnx"))), 9, "executorch", "2026-12-25T10:00:00Z")),
    )

    @AfterTest fun stop() { dir.deleteRecursively() }

    private fun choices(name: String) = page.items.single { it.text == name }.choices.associate { it.label to it.act }

    @Test
    fun `a merged graph opens, and so does each model in it that is still there`() {
        assertEquals(3, page.count)
        val offered = choices("both")
        // The folder has a space in it: the command line is read back as one word
        assertEquals(listOf("onnx", "view", both.path), CommandLine.split((offered["Graph"] as Act.Command).line))
        assertEquals(listOf("onnx", "view", left.path), CommandLine.split((offered["Graph of a"] as Act.Command).line))
        assertTrue("Graph of b" !in offered)
        assertEquals(Act.Command("group json both"), offered["JSON"])
        assertEquals(Act.Command("group json both --edit"), offered["Edit JSON"])
    }

    @Test
    fun `a group offers the graphs of its models when it has any`() {
        assertEquals(Act.Command("group graph weather --env default"), choices("weather")["Graph"])
        assertEquals(setOf("Open", "Back"), choices("none").keys)
    }

    @Test
    fun `it draws with what was merged`() {
        for (width in listOf(60, 96, 200)) assertTrue(Home(listOf(page)).apply { open("Groups") }.draw(width, 30).plain().any { "both" in it && "merged graph" in it }, "$width")
    }

    @Test
    fun `files open in the editor the terminal names, else in nano`() {
        assertEquals("nvim", editorCommand(mapOf("VISUAL" to "", "EDITOR" to "nvim")::get))
        assertEquals("code -w", editorCommand(mapOf("VISUAL" to "code -w", "EDITOR" to "nvim")::get))
        assertEquals(null, editorCommand(mapOf("PATH" to dir.path)::get), "no nano there")
        File(dir, "nano").apply { writeText("") }.setExecutable(true)
        assertEquals("nano", editorCommand(mapOf("EDITOR" to " ", "PATH" to dir.path)::get))
    }
}
