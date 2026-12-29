package org.example.project.util

import org.example.project.components.terminal.window.controller.runtime.LogTexts
import org.example.project.components.terminal.window.controller.runtime.SessionLog
import org.example.project.components.terminal.window.controller.runtime.textForLog
import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** What the logs hold of what people write and what is written back, and the switch over it */
class LogTextsTest {
    private val dir = createTempDirectory("logs").toFile()

    @AfterTest
    fun back() { System.clearProperty("vektor.logTexts"); dir.deleteRecursively() }

    private fun logged(keep: Boolean): String {
        val file = File(dir, "sessions.log")
        SessionLog("m", 1, file, keepTexts = keep, keepAnswers = keep).apply {
            run("read this card", listOf("4242 4242 4242 4242"), 12)
            error("read this card", IllegalStateException("can't read 4242"))
        }
        return file.readText()
    }

    @Test
    fun `an answer that is not kept is logged by its length`() {
        val said = logged(keep = false)
        assertTrue("(14 characters, not kept) -> (19 characters, not kept) (12 ms)" in said, said)
        assertTrue("IllegalStateException" in said)
        assertFalse("4242" in said || "card" in said, said)
    }

    @Test
    fun `one that is kept is written`() {
        val said = logged(keep = true)
        assertTrue("\"read this card\" -> 4242 4242 4242 4242 (12 ms)" in said && "can't read 4242" in said, said)
    }

    @Test
    fun `the switch turns them on, or off everywhere`() {
        System.setProperty("vektor.logTexts", "on")
        assertTrue(LogTexts.on && !LogTexts.off)
        System.setProperty("vektor.logTexts", "off")
        assertTrue(LogTexts.off && !LogTexts.on)
        assertEquals("(2 characters, not kept)", textForLog("hi", keep = true))
    }
}
