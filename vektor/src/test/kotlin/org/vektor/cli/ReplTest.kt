package org.vektor.cli

import kotlin.test.*

/** The prompt's lines and its own commands, as they are typed */
class ReplTest {
    private val repl = Repl(Options(quiet = true))
    @BeforeTest fun start() = testAmp()
    private fun typed(vararg lines: String) = printed { lines.count { !repl.handleLine(it) } }

    @Test
    fun `lines run and what they define stays`() {
        val printed = typed("val twice = { x: Int -> x * 2 }", "println(twice(21))", "fun more(x: Int): Int {", "    return x + 1", "}", "", "println(more(1))")
        assertEquals(listOf("42", "2"), printed.out.lines().filter { it.toIntOrNull() != null }, printed.out + printed.err)
        assertTrue("Forgotten" in typed(":reset").out)
        assertTrue("twice" in typed("println(twice(1))").let { it.err + it.out })
    }

    @Test
    fun `quit in every spelling leaves`() {
        for (line in listOf(":quit", ":q", "exit", "quit()")) assertEquals(1, typed(line).code, line)
        assertEquals(0, typed("", ":help", "help").code)
    }

    @Test
    fun `its own commands`() {
        val help = typed(":help").out
        for (command in listOf(":ui", ":served", ":graph x", "session list")) assertTrue(command in help, command)
        assertTrue("fineTune(" in typed("help(fineTune)").out)
        assertTrue("Nothing of the API" in typed(":api zzzqqq").out)
        assertTrue("No command :nonsense" in typed(":nonsense").err)
        assertTrue("Missing: the model's name" in typed(":graph").err)
        assertTrue("Missing: the jar's name" in typed(":setup").err)
        assertTrue("needs a terminal" in typed(":ui").err)
        assertTrue("open" in typed(":session").out)
        assertTrue("No open session is named" in typed(":terminate nobody").out)
        assertTrue(":terminate <name or #id>" in typed(":terminate").out)
        assertTrue("packages.setConfig" in typed(":config --help").out)
        assertTrue("env '" in typed(":env").out)
        typed(":clear", ":runs", ":load no-such-file.kts")
    }

    @Test
    fun `a command line of vektor runs in the prompt`() {
        assertTrue("default" in typed("vektor env list").out)
        assertTrue("usage: vektor model" in typed("vektor model --help").out)
        assertTrue("usage: vektor" in typed("vektor --help").out)
        assertTrue("This is the prompt" in typed("vektor -q").out)
        assertTrue(Banner.versionLine in typed("vektor --version").out)
        assertTrue(typed("vektor --nonsense").err.isNotEmpty())
        // And without vektor before it
        assertEquals(typed("vektor env list").out, typed("env list").out)
        assertTrue("usage: vektor model" in typed("model list --help").out)
        assertTrue("No command 'sessions'; it is 'session'" in typed("sessions list").err)
        assertTrue("No action 'lst' for model" in typed("model lst").err)
    }
}
