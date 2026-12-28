package vektor

import org.amie.api.InterpreterArguments
import org.amie.api.VInterp
import org.example.project.components.terminal.initMod.JavaFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class WithInterpreterTest {
    private val text = "0.1 0.2 0.3 0.4"

    private fun gpuSessions(model: String) = OrtSessions.all.filter { model in it.path }.map { it.gpu }

    // A build machine may have no GPU: there the refusal is all there is to see
    private fun assumeGpu() {
        JavaFixtures.model("wi-probe")
        val problem = runCatching { withInterpreter("--gpu") { initMod("wi-probe").predict(text) } }.exceptionOrNull()
        assumeTrue("no GPU here: ${problem?.message}", problem == null || "can't be opened on the GPU" !in problem.message.orEmpty())
        problem?.let { throw it }
    }

    @Test
    fun withoutArgumentsItRunsOnTheCpuAndClosesWhatItOpened() {
        JavaFixtures.model("wi-plain")
        val label = withInterpreter {
            initMod("wi-plain").predict(text).also { assertEquals(listOf(false), gpuSessions("wi-plain")) }
        }
        assertTrue("$label is one of its labels", label in JavaFixtures.labels)
        assertEquals("closed after it", emptyList<Boolean>(), gpuSessions("wi-plain"))
    }

    @Test
    fun aProgramHandsOverItsOwnArguments() {
        val args = arrayOf("--name", "nightly", "--threads", "2")
        val inside = withInterpreter(*args) {
            JavaFixtures.model("wi-args")
            initMod("wi-args").predict(text)
            VInterp.sessions() to Engine.current
        }
        assertTrue(inside.first.toString(), inside.first.any { it.endsWith("closable library:nightly") })
        assertEquals(Engine(gpu = false, threads = 2), inside.second)
        assertEquals("only in the block", Engine(), Engine.current)
    }

    @Test
    fun theOptionsAreRead() {
        val read = InterpreterArguments.parse(listOf("--gpu", "--threads=4", "-e", "ml", "--amp=/tmp/AMP", "--name", "job"))
        assertEquals(InterpreterArguments(Engine(gpu = true, threads = 4), "ml", File("/tmp/AMP"), "job"), read)
        assertEquals(Engine(), InterpreterArguments.parse(emptyList()).engine)
    }

    @Test
    fun whatItDoesNotKnowIsRefusedBeforeTheBlockRuns() {
        for (wrong in listOf(listOf("--cuda"), listOf("input.csv"), listOf("--threads"), listOf("--threads", "many"), listOf("--threads=0"), listOf("--gpu=yes"), listOf("--env="))) {
            var ran = false
            val failure = runCatching { withInterpreter(*wrong.toTypedArray()) { ran = true } }.exceptionOrNull()
            assertTrue("$wrong: $failure", failure is IllegalArgumentException)
            assertFalse("$wrong ran the block", ran)
        }
    }

    @Test
    fun aBlockOnTheGpuAnswersAsOnTheCpu() {
        assumeGpu()
        JavaFixtures.model("wi-gpu")
        val cpu = withInterpreter { initMod("wi-gpu").scores(text) }
        val gpu = withInterpreter("--gpu") {
            initMod("wi-gpu").scores(text).also { assertEquals(listOf(true), gpuSessions("wi-gpu")) }
        }
        assertEquals(cpu.keys, gpu.keys)
        cpu.forEach { (label, score) -> assertEquals(label, score.toDouble(), gpu.getValue(label).toDouble(), 1e-4) }
    }

    @Test
    fun theChoiceReachesABackgroundBlockAndEndsWithItsOwnBlock() {
        assumeGpu()
        JavaFixtures.model("wi-async")
        withInterpreter("--gpu") {
            assertEquals(listOf(true), ortAsync("bg") { initMod("wi-async").predict(text); gpuSessions("wi-async") }.await())
            withInterpreter { initMod("wi-async").predict(text); assertEquals("the inner block's own", listOf(false), gpuSessions("wi-async")) }
            initMod("wi-async").predict(text)
            assertEquals("the outer block's again", listOf(true), gpuSessions("wi-async"))
        }
    }
}
