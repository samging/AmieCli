package org.example.project.robustness

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.envBuilder.envRoot
import org.example.project.components.terminal.window.controller.runtime.ModelAdapter
import org.example.project.components.terminal.window.controller.script.ScriptRunner
import org.example.project.components.terminal.window.controller.script.consoleText
import java.io.File
import java.nio.file.Path
import java.util.Collections
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What calls itself, given something that never ends: it stops, and says so, and never overflows the stack */
class RecursionTest {
    private val stamp = System.nanoTime()
    private val group = "amie.loop$stamp"
    private val cache = File(envRoot, "caches/modules-2/files-2.1/$group")
    private val said = Collections.synchronizedList(ArrayList<String>())

    @BeforeTest fun listen() { headlessConsole = { said += it.message.orEmpty() } }
    @AfterTest fun stop() {
        headlessConsole = null
        cache.deleteRecursively()
        File(envRoot, "loop_$stamp").deleteRecursively()
    }

    private fun pom(module: String, body: String) = File(cache, "$module/1/$module-1.pom").run {
        parentFile.mkdirs()
        File(parentFile, "$module-1.module.missing").writeText("")
        File(parentFile, "$module-1.jar.missing").writeText("")
        writeText("<project><groupId>$group</groupId><artifactId>$module</artifactId><version>1</version>$body</project>")
    }

    private fun ref(module: String, more: String = "") = "<groupId>$group</groupId><artifactId>$module</artifactId><version>1</version>$more"
    private fun dep(module: String, more: String = "") = "<dependency>${ref(module, more)}</dependency>"

    private fun packagesOf(module: String): List<String> =
        ScriptEnvironments.peek("loop $stamp").also { it.source(EnvPlan("loop $stamp", "local", listOf("$group:$module:1"))) }.packages.map { it.removePrefix("$group:") }

    @Test
    fun aPathIsShownAsItIs() {
        // A Path is an Iterable of Paths, whose own name iterates to itself for ever
        assertEquals(File("a/b.txt").path, consoleText(Path.of("a/b.txt")))
        assertEquals("x: a\ny: b", consoleText(mapOf("x" to Path.of("a"), "y" to Path.of("b"))))
    }

    @Test
    fun aListInItselfIsSaidToBeInItself() {
        val list = ArrayList<Any>(listOf("first")).also { it.add(it) }
        assertEquals("first\n(contains itself)", consoleText(list))
        val map = HashMap<String, Any>().also { it["me"] = listOf(it) }
        assertEquals("me: (contains itself)", consoleText(map))
        val array = arrayOfNulls<Any>(1).also { it[0] = it }
        assertEquals("(contains itself)", consoleText(array))
        // The same list twice side by side is no loop
        val twice = listOf(1, 2)
        assertEquals("1\n2\n1\n2", consoleText(listOf(twice, twice)))
    }

    @Test
    fun aVeryDeepListEnds() {
        var deep: Any = "end"
        repeat(100_000) { deep = listOf(deep) }
        assertTrue(consoleText(deep).length < 1000)
    }

    @Test
    fun aRequestNestedTooDeepIsRefused() {
        val spec = TensorSpec("x", listOf(1L, 4L), "float32")
        val deep = (1..20_000).fold(JsonPrimitive(1) as JsonElement) { inner, _ -> JsonArray(listOf(inner)) }
        val refused = assertFailsWith<IllegalArgumentException> { ModelAdapter.tensor(deep, spec) }
        assertTrue("deep" in refused.message.orEmpty(), refused.message)
        assertEquals(listOf(1L, 4L), ModelAdapter.tensor(Json.parseToJsonElement("[[1,2,3,4]]"), spec).shape)
    }

    @Test
    fun aPomThatIsItsOwnParentEnds() {
        pom("self", "<parent>${ref("self")}</parent>")
        assertEquals(listOf("self:1"), packagesOf("self"))
        assertTrue(said.any { "own parent" in it }, "$said")
    }

    @Test
    fun parentsAndBomsInACircleEnd() {
        pom("a", "<parent>${ref("b")}</parent><dependencies>${dep("leaf")}</dependencies>")
        pom("b", "<dependencyManagement><dependencies>${dep("c", "<type>pom</type><scope>import</scope>")}</dependencies></dependencyManagement>")
        pom("c", "<parent>${ref("a")}</parent>")
        pom("leaf", "")
        assertEquals(listOf("a:1", "leaf:1"), packagesOf("a"))
    }

    @Test
    fun dependenciesInACircleAreTakenOnce() {
        pom("one", "<dependencies>${dep("two")}</dependencies>")
        pom("two", "<dependencies>${dep("one")}</dependencies>")
        assertEquals(listOf("one:1", "two:1"), packagesOf("one"))
    }

    @Test
    fun aScriptThatNeverStopsCallingItselfFailsAndTheNextOneRuns() {
        val problem = ScriptRunner.run("fun down(n: Int): Int = down(n + 1) + 1\ndown(0)")
        assertTrue("StackOverflow" in assertNotNull(problem), problem)
        assertNull(ScriptRunner.run("log(\"still \" + (1 + 1))"))
        assertTrue(said.any { it == "still 2" }, "$said")
    }
}
