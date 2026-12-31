package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.modules.ModelUsage
import org.example.project.components.terminal.window.controller.util.ModelMemory
import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What the Resources page says of each model: its memory, its runs and who uses it */
class ModelUsageTest {
    private val vektor = ModelFixtures.script()
    // 24 MB of weights, enough to tell from the noise of the process
    private val big = 2048 to 3072

    @Test
    fun aLoadedModelIsMeasuredAndCountedUntilItCloses() {
        ModelFixtures.importedFolder("usage-big", mapOf("model.onnx" to ModelFixtures.denseOnnx(big.first, big.second)))
        val before = ModelUsage.now().map { it.key }.toSet()
        fun mine() = ModelUsage.now().filter { it.key !in before }
        vektor.ortStatic("usage") { vektor.initModel("usage-big") }.use { m ->
            // initModel tries a model as it opens it, which are runs too
            val opening = mine().single().runs
            repeat(3) { m.run(FloatArray(big.first)) }
            val row = mine().single()
            assertTrue(row.took!!.fileBytes > 20 * ModelFixtures.MB, "$row")
            assertTrue(row.took!!.bytes in 10 * ModelFixtures.MB..300 * ModelFixtures.MB, "$row")
            assertEquals(opening + 3, row.runs)
            assertTrue(row.usedBy.any { "usage" in it }, "the scope that holds it: $row")
            val said = LiveSessions.here().models!!.single { it.key == row.key }
            assertEquals(row.took!!.bytes, said.bytes)
        }
        assertEquals(emptyList(), mine())
    }

    @Test
    fun loadsAtOnceAreNotMeasuredAndAFailedOneLeavesNoTrace() {
        val inside = CountDownLatch(1)
        val done = CountDownLatch(1)
        var outer: Long? = 1
        val other = thread { outer = ModelMemory.measuring { inside.countDown(); done.await() }.second }
        inside.await()
        assertNull(ModelMemory.measuring { }.second)
        done.countDown()
        other.join()
        assertNull(outer, "the load the other one fell into")

        assertFailsWith<IllegalStateException> { ModelMemory.measuring { error("no model") } }
        if (System.getProperty("os.name").startsWith("Windows")) return // MemoryNow reads nothing there
        // The process is measured, and what Java gives back meanwhile is taken off: the best of three, each kept until the end
        val direct = List(3) { ModelMemory.measuring { java.nio.ByteBuffer.allocateDirect(64 shl 20).also { b -> for (i in 0 until b.capacity() step 4096) b.put(i, 1) } } }
        assertTrue(direct.maxOf { it.second ?: 0 } > 50 * ModelFixtures.MB, "measured again after a failure: ${direct.map { it.second }}")
    }
}
