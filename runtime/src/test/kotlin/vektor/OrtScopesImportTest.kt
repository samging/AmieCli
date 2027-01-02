package vektor

import org.example.project.components.terminal.initModel.JavaFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import vektor.ortScopes.getValue
import vektor.ortScopes.ortAsync
import vektor.ortScopes.ortClosable
import vektor.ortScopes.ortLimited
import vektor.ortScopes.ortRequired
import vektor.ortScopes.ortStatic

/** The ort blocks imported from [ortScopes] and called bare, in a program with no withInterpreter around them */
class OrtScopesImportTest {
    private val text = "0.1 0.2 0.3 0.4"

    private fun open(model: String) = OrtSessions.all.count { model in it.path }

    @After
    fun nothingIsKept() {
        listOf("os-static", "os-limited").forEach { ortScopes.free(it) }
    }

    @Test
    fun whatABlockKeepsIsPrintedAndFreedByTheSameName() {
        JavaFixtures.model("os-kept")
        val model by ortStatic("os-static") { initModel("os-kept") }
        assertTrue(model.predict(text) in JavaFixtures.labels)
        assertEquals(1, ortScopes.print().count { it.startsWith("os-static: ") })
        assertEquals(1, ortScopes.free("os-static"))
        assertEquals(0, open("os-kept"))
        assertEquals(0, ortScopes.print().count { it.startsWith("os-static: ") })
    }

    @Test
    fun everyBlockIsThere() {
        JavaFixtures.model("os-each")
        val label by ortClosable("os-once") { initModel("os-each").predict(text) }
        assertTrue(label in JavaFixtures.labels)
        assertEquals("closed with its block", 0, open("os-each"))
        val later by ortAsync("os-async") { initModel("os-each").predict(text) }
        assertEquals(label, later)
        assertEquals(0, open("os-each"))
        val recent by ortLimited("os-limited", 2) { initModel("os-each") }
        assertEquals(label, recent.predict(text))
        assertTrue(ortScopes.print().toString(), ortScopes.print().any { it.startsWith("os-limited: ") && "1 of 2" in it })
        val some by ortRequired("os-required") { listOf(1, 2) }
        assertEquals(3, some.sum())
        var ran = 0
        val lazily by ortStatic("os-static").lazy { ++ran }
        assertEquals(0, ran)
        assertEquals(2, lazily + lazily)
        assertEquals(1, ran)
    }

    @Test
    fun aBlockOfWithInterpreterHasTheSameOne() {
        JavaFixtures.model("os-same")
        withInterpreter {
            assertSame(vektor.ortScopes, ortScopes)
            ortScopes.ortStatic("os-static") { initModel("os-same") }
        }
        assertEquals("kept past the block", 1, open("os-same"))
        assertEquals(1, vektor.ortScopes.free("os-static"))
    }
}
