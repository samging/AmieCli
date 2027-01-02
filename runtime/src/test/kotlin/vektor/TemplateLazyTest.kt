package vektor

import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import org.example.project.components.terminal.window.controller.script.TemplateRuns
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** `val shout by template("shout")` starts nothing: the template's first line runs at the first `shout("…")`, once, and never without one */
class TemplateLazyTest {
    private val name = "lazy-${System.nanoTime()}"
    private val starts = File.createTempFile("starts", ".txt").apply { delete() }

    @After
    fun remove() {
        starts.delete()
        ScriptTemplates.list().filter { it.name == name }.forEach { ScriptTemplates.delete(it.id) }
    }

    private fun save() = ScriptTemplates.save(name, """
        java.io.File("${starts.invariantSeparatorsPath}").appendText("started\n")
        while (true) {
            val line = input() ?: break
            output(line.uppercase() + "!")
        }
    """.trimIndent())

    private fun runs() = TemplateRuns.active.filter { it.name == name }

    @Test
    fun nothingRunsBeforeTheFirstCall() {
        save()
        val run = withInterpreter {
            val shout by template(name)
            assertEquals("template, not started", shout.toString())
            // Long enough for a start in the background to leave its line
            Thread.sleep(1_500)
            assertFalse("the line before the first call started it", starts.exists())
            assertEquals(0, runs().size)

            assertEquals("HELLO!", shout("hello"))
            assertEquals("AGAIN!", shout("again"))
            assertEquals("one start for both calls", listOf("started"), starts.readLines())
            assertSame(runs().single(), shout.run)
            shout.run
        }
        assertFalse("it ends with the block", run.state.running)
    }

    @Test
    fun oneThatIsNeverCalledNeverStarts() {
        save()
        withInterpreter {
            val shout by template(name)
            shout.close()
            assertEquals("template, not started", shout.toString())
        }
        Thread.sleep(500)
        assertFalse(starts.exists())
        assertEquals(0, runs().size)
    }

    /** Not even its name is looked up before, so a wrong one is an error of the call, not of the line that names it */
    @Test
    fun aNameThatIsNotThereFailsAtTheCall() {
        withInterpreter {
            val missing by template("$name-missing")
            val problem = runCatching { missing("hello") }.exceptionOrNull()
            assertTrue(problem.toString(), problem != null && "$name-missing" in problem.message.orEmpty())
        }
    }
}
