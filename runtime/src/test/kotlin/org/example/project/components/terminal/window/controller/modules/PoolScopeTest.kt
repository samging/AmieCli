package org.example.project.components.terminal.window.controller.modules

import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

private fun fakeModel(): InteractionModel = object : InteractionModel {
    override fun inference(text: String) = listOf("a:1.0")
    override fun getStatus(): Any = "fake"
    override fun close() {}
}

class PoolScopeTest {

    private fun session(id: Int, name: String) =
        ModelSession(id, name, fakeModel(), logFile = File.createTempFile("session", ".log").also { it.deleteOnExit() })

    @Test
    fun poolLinksAndReasons() {
        val provider = Any(); val dependent = Any(); val other = Any()
        val key = PoolKey.modelSession("m", 1)
        ModelPool.addSession(provider, "model m #1", provides = setOf(key))
        ModelPool.addSession(dependent, "group g #1", needs = setOf(key))
        ModelPool.addSession(other, "package p")
        assertEquals(listOf("group g #1"), ModelPool.dependentsOf(provider))
        assertEquals(emptyList(), ModelPool.dependentsOf(other))
        ModelPool.ensureRequirements(dependent)
        ModelPool.removeSession(provider, "freed with ortScopes.free(\"x\")")
        val e = assertFailsWith<MissingRequirementException> { ModelPool.ensureRequirements(dependent) }
        println(e.message)
        assertTrue("ortScopes.free" in e.message!!)
        ModelPool.removeSession(dependent); ModelPool.removeSession(other)
    }

    @Test
    fun requiredKeptOnlyWhileSomethingNeedsIt() {
        val a = session(9001, "alpha")
        OrtScopes.required("req") { OrtScopes.opened(a, true) }
        val unrelated = Any()
        ModelPool.addSession(unrelated, "package unrelated")
        val group = Any()
        ModelPool.addSession(group, "group g #7", needs = setOf(PoolKey.modelSession("alpha", 9001)))

        Thread.sleep(3000)
        assertFalse(a.closed, "a group needs it, so the required scope keeps it")

        ModelPool.removeSession(group)
        Thread.sleep(3000)
        assertTrue(a.closed, "nothing needs it, and the unrelated package does not keep it")

        val later = Any()
        ModelPool.addSession(later, "group g #8", needs = setOf(PoolKey.modelSession("alpha", 9001)))
        val e = assertFailsWith<MissingRequirementException> { ModelPool.ensureRequirements(later) }
        println(e.message)
        assertTrue("ortRequired 'req'" in e.message!!)
        ModelPool.removeSession(later); ModelPool.removeSession(unrelated)
    }

    @Test
    fun requiredNotKeptByUnrelatedSessionsAlone() {
        val b = session(9002, "beta")
        OrtScopes.required("req2") { OrtScopes.opened(b, true) }
        val pkg = Any()
        ModelPool.addSession(pkg, "package busy", isClosed = { false })
        Thread.sleep(3000)
        assertTrue(b.closed, "a package that needs nothing of it doesn't keep it")
        ModelPool.removeSession(pkg)
    }
}
