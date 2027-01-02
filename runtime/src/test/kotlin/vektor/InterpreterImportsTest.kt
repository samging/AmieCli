package vektor

import org.example.project.components.terminal.window.controller.script.ScriptLogger
import java.io.File
import java.lang.reflect.Modifier
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A program imports the calls of a script one by one: none is left that only an object has */
class InterpreterImportsTest {
    /** What is a script's alone, and why */
    private val scriptsOnly = setOf(
        // Its console: a program has its own, and `error` and `log` would take the place of Kotlin's under import vektor.*
        "log", "info", "error", "data", "logInfo", "input", "output",
        // Its env, which a program has from its build, or withInterpreter("--env", name)
        "import", "implementation", "importPlugin", "internalEnv",
        // Other names of sessions(), ortStatic, importModel and the enum vektor.convert
        "getSessions", "ortSessions", "ortForever", "importModelTensorflow", "getConvert",
    )

    private val blocks = setOf("ortClosable", "ortStatic", "ortRequired", "ortLimited", "ortBounded", "ortAsync", "getOrtScopes")

    @Test
    fun `every call of a script is imported by its name`() {
        val here = Class.forName("vektor.vektor").methods.filter { Modifier.isStatic(it.modifiers) }.map { it.name }.toSet()
        val calls = ScriptLogger::class.java.methods.filter { '$' !in it.name && '-' !in it.name && !it.isSynthetic }.map { it.name }.toSet()
        assertEquals(emptySet(), calls - here - scriptsOnly - blocks - Any::class.java.methods.map { it.name }.toSet())
        assertEquals(emptySet(), scriptsOnly - calls, "no call of a script any more")
    }

    @Test
    fun `they are called bare`() {
        val csv = File.createTempFile("rows", ".csv").apply { deleteOnExit(); writeText("text,label\n" + (1..6).joinToString("") { "one $it,a\ntwo $it,b\n" }) }
        val rows = readFile(csv)!!
        assertEquals(listOf("a", "b"), rows.labels)
        assertTrue(checkData(rows))
        assertEquals(12, sourceFile(csv).first)
        assertEquals("accuracy", buildOptions(pickBy = "accuracy").pickBy)
        assertTrue(!hasModel("no-such-model"))
        assertNull(modelBuilder("nothing", readFile(File("no-such.csv"))).modelName)
        assertEquals("hi", shell("echo hi").out.trim())
    }
}
