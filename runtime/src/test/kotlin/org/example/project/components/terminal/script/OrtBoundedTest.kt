package org.example.project.components.terminal.script

import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import org.example.project.components.terminal.window.controller.util.HoldsMemory
import org.example.project.components.terminal.window.controller.util.ModelMemory
import vektor.InteractionModel
import vektor.ortScopes
import vektor.ortScopes.ortBounded
import java.io.File
import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** ortBounded keeps as many models as its memory holds; the models here take what they say */
class OrtBoundedTest {
    private val name = "bounded-${System.nanoTime()}"
    private val mb = 1L shl 20

    private class Fake(override val holders: List<Any> = emptyList()) : InteractionModel, HoldsMemory {
        override fun inference(text: String) = listOf("yes:1.0")
        override fun getStatus(): Any = "fake"
        override fun close() {}
    }

    private fun part(megabytes: Long) = Any().also { ModelMemory.remember(it, megabytes * mb, 0) }

    private fun model(vararg parts: Any) =
        ModelSession(ids++, "m$ids", Fake(parts.toList()), "fake", File.createTempFile("fake", ".log").apply { deleteOnExit() })

    private fun ModelSession.asked(new: Boolean = true) = OrtScopes.opened(this, new)

    @AfterTest fun free() { ortScopes.free(name) }

    @Test
    fun `the one asked for longest ago is closed when it takes more`() {
        val (a, b, c) = List(3) { model(part(400)) }
        val first by ortBounded(name, "1 GB") { a.asked() }
        ortBounded(name, "1 GB") { b.asked() }
        assertTrue(listOf(a, b).none { it.closed })
        assertEquals(1, ortScopes.print().count { it.startsWith("$name: ") && it.endsWith("(bounded, 800.0 MB of 1.00 GB)") }, ortScopes.print().toString())
        // Asked for again, a is the newest: b goes
        ortBounded(name, "1 GB") { a.asked(new = false) }
        ortBounded(name, "1 GB") { c.asked() }
        assertEquals(listOf(false, true, false), listOf(a, b, c).map { it.closed })
        assertEquals("yes", first.predict("x"))
        // A smaller amount lets go at once
        assertEquals(5, ortBounded(name, "500 MB") { 5 })
        assertEquals(listOf(true, false), listOf(a, c).map { it.closed })
        assertEquals(1, ortScopes.free(name))
    }

    @Test
    fun `what models share is counted once, and goes with the last of them`() {
        val encoder = part(600)
        val heads = List(3) { model(part(10), encoder) }
        heads.forEach { h -> ortBounded(name, "700 MB") { h.asked() } }
        assertTrue(heads.none { it.closed }, "630 MB together")
        val other = model(part(300))
        ortBounded(name, "700 MB") { other.asked() }
        assertTrue(heads.all { it.closed } && !other.closed, "the encoder is there until the last head goes")
    }

    @Test
    fun `what a running block opened is not closed by it`() {
        val before = model(part(100))
        ortBounded(name, "1 GB") { before.asked() }
        // An encoder and its decoder, more than there is room for together
        val pair = List(2) { model(part(700)) }
        ortBounded(name, "1 GB") { pair.forEach { it.asked() } }
        assertTrue(before.closed && pair.none { it.closed })
        // Nor by another block going on beside it
        val opened = CountDownLatch(1); val go = CountDownLatch(1)
        val slow = model(part(700))
        val t = thread { ortBounded(name, "1 GB") { slow.asked(); opened.countDown(); go.await() } }
        opened.await()
        assertTrue(pair.all { it.closed })
        val quick = model(part(700))
        ortBounded(name, "1 GB") { quick.asked() }
        assertTrue(!slow.closed && !quick.closed)
        go.countDown(); t.join()
        ortBounded(name, "1 GB") { }
        assertEquals(listOf(true, false), listOf(slow, quick).map { it.closed })
    }

    @Test
    fun `a model counts for its weights at least, unless they stay in their file`() {
        fun took(measured: Long?, mapped: Boolean) = ModelMemory.bytesOf(listOf(Any().also { ModelMemory.remember(it, measured, 264 * mb, mapped) }))
        assertEquals(264 * mb, took(48 * mb, mapped = false))
        assertEquals(300 * mb, took(300 * mb, mapped = false))
        assertEquals(48 * mb, took(48 * mb, mapped = true))
        assertEquals(264 * mb, took(null, mapped = true))
    }

    @Test
    fun `an amount of memory is a number and its unit`() {
        assertEquals(4L shl 30, ModelMemory.parse("4 GB"))
        assertEquals(1536 * mb, ModelMemory.parse(" 1.5gb "))
        assertEquals(512 * mb, ModelMemory.parse("512 MB"))
        for (wrong in listOf("4", "GB", "-1 GB", "0 MB", "4 TB", "50%", "")) assertNull(ModelMemory.parse(wrong), wrong)
        assertTrue("such as \"4 GB\"" in assertFailsWith<IllegalArgumentException> { ortBounded(name, "four") { 1 } }.message!!)
    }

    companion object { private var ids = 900_000 }
}
