package org.vektor.cli

import java.io.ByteArrayOutputStream
import java.io.PrintStream
import kotlin.test.*

class ClearBelowTest {
    private fun sent(atTerminal: Boolean) = ByteArrayOutputStream().also { Output.clearBelow(PrintStream(it), atTerminal) }.toString()

    @Test
    fun `what another program left below the cursor is erased, at a terminal alone`() {
        assertEquals("\u001b[J", sent(atTerminal = true))
        assertEquals("", sent(atTerminal = false))
    }

    @Test
    fun `a pipe or a file gets no code`() {
        assertFalse("\u001b" in printed { Vektor.main(listOf("--version")) }.out)
    }
}
