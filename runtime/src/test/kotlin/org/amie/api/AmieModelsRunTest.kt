package org.amie.api

import org.example.project.components.terminal.initMod.JavaFixtures
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList

/** AmieModels.run from Kotlin: the interpreter's API as the block's receiver, managed as a main.kts run is */
class AmieModelsRunTest {
    @After
    fun quiet() = AmieModels.onLog(null)

    @Test
    fun theBlockHasTheApiAsItsReceiverAndClosesWhatItOpened() {
        JavaFixtures.model("kt-run")
        val inside = CopyOnWriteArrayList<String>()
        val label = AmieModels.run("kt") {
            val model = initMod("kt-run")
            inside += AmieModels.sessions()
            model.predict("0.1 0.2 0.3 0.4")
        }
        assertTrue("$label is one of its labels", label in JavaFixtures.labels)
        assertTrue("open during the block, in its ortClosable scope: $inside", inside.any { it.endsWith("closable library:kt") })
        assertTrue("closed after it: ${AmieModels.sessions()}", AmieModels.sessions().none { "library:kt" in it })
    }

    @Test
    fun anOrtClosableBlockInsideClosesFirst() {
        JavaFixtures.model("kt-nested")
        val during = CopyOnWriteArrayList<String>()
        val answer = AmieModels.run("outer") {
            val inner = ortClosable("inner") {
                initMod("kt-nested").predict("0.4 0.3 0.2 0.1").also { during += AmieModels.sessions() }
            }
            during += "after inner: " + AmieModels.sessions().joinToString()
            inner
        }
        assertTrue("$answer is one of its labels", answer in JavaFixtures.labels)
        assertTrue("in the inner block's scope: $during", during.first().endsWith("closable inner"))
        assertEquals("closed when the inner block ended: $during", "after inner: ", during.last())
    }

    @Test
    fun whatTheBlockLogsReachesOnLog() {
        val lines = CopyOnWriteArrayList<String>()
        AmieModels.onLog { lines += it }
        AmieModels.run("logs") { log("hello from a program") }
        assertTrue(lines.toString(), "hello from a program" in lines)
    }

    @Test
    fun aFailingBlockStillClosesWhatItOpened() {
        JavaFixtures.model("kt-fails")
        val failure = runCatching {
            AmieModels.run("fails") {
                initMod("kt-fails")
                // error(...) here is the interpreter's, which logs a line: a throw stops the block
                throw IllegalStateException("stopped on purpose")
            }
        }.exceptionOrNull()
        assertEquals("stopped on purpose", failure?.message)
        assertTrue(AmieModels.sessions().toString(), AmieModels.sessions().none { "library:fails" in it })
    }
}
