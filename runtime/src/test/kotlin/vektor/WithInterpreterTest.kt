package vektor

import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.vektor.api.InterpreterArguments
import org.vektor.api.VInterp
import org.example.project.components.terminal.initModel.JavaFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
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
        val problem = runCatching { withInterpreter("--gpu") { initModel("wi-probe").predict(text) } }.exceptionOrNull()
        assumeTrue("no GPU here: ${problem?.message}", problem == null || "can't be opened on the GPU" !in problem.message.orEmpty())
        problem?.let { throw it }
    }

    @Test
    fun withoutArgumentsItRunsOnTheCpuAndClosesWhatItOpened() {
        JavaFixtures.model("wi-plain")
        val label = withInterpreter {
            initModel("wi-plain").predict(text).also { assertEquals(listOf(false), gpuSessions("wi-plain")) }
        }
        assertTrue("$label is one of its labels", label in JavaFixtures.labels)
        assertEquals("closed after it", emptyList<Boolean>(), gpuSessions("wi-plain"))
    }

    @Test
    fun aProgramHandsOverItsOwnArguments() {
        val args = arrayOf("--name", "nightly", "--threads", "2")
        val inside = withInterpreter(*args) {
            JavaFixtures.model("wi-args")
            initModel("wi-args").predict(text)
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
    fun aModelOpenedByItselfStaysOpenUntilItIsClosed() {
        JavaFixtures.model("wi-open")
        vektor.initModel("wi-open", "--threads", "2").use { model ->
            assertTrue(model.predict(text) in JavaFixtures.labels)
            assertTrue(vektor.sessions().toString(), vektor.sessions().any { "onnx:" in it })
            assertEquals(listOf(false), gpuSessions("wi-open"))
        }
        assertEquals("closed by use", emptyList<Boolean>(), gpuSessions("wi-open"))
        assertEquals(VInterp.amp(), vektor.amp())
        assertEquals(VInterp.script(), vektor.script())
        for (wrong in listOf("--env=ml", "--name=job", "--cuda")) {
            assertTrue(wrong, runCatching { vektor.initModel("wi-open", wrong) }.exceptionOrNull() is IllegalArgumentException)
        }
    }

    /** The three bounded calls, imported and in a block. The small program needs ExecuTorch and no converters */
    @Test
    fun aProgramIsOpenedBounded() {
        assumeTrue(modelrt.runtime.ExecuTorchRuntime.canBound && org.example.project.components.terminal.conversion.ModelConversions.runtimeMissing(org.example.project.components.terminal.conversion.ModelFile.PTE) == null)
        val pte = File(VInterp.amp(), "models/ptdPte/wi-bounded/wi-bounded.pte").apply { parentFile.mkdirs(); writeBytes(WithInterpreterTest::class.java.getResource("/packs.pte")!!.readBytes()) }
        fun InteractionModel.bounded() = use { (it as org.example.project.components.terminal.conversion.NativeModel).bounded && it.run(FloatArray(10)).isNotEmpty() }
        // One after the other: a program is open once, and closed for everyone who has it
        val calls = listOf<() -> InteractionModel>({ initModelBounded(pte) }, { initModelBounded("wi-bounded", "--threads", "2") }, { openModelBounded(pte) }, { openModelBounded("wi-bounded") },
            { initModelBoundedForce(pte) }, { initModelBoundedForce("wi-bounded") })
        calls.forEachIndexed { i, open -> assertTrue("call $i", open().bounded()) }
        withInterpreter { assertTrue(initModelBounded(pte).bounded() && openModelBounded("wi-bounded").bounded() && initModelBoundedForce(pte).bounded()) }
        assertFalse(initModelOptimized(pte).use { (it as org.example.project.components.terminal.conversion.NativeModel).bounded })
    }

    @Test
    fun threadsReachExecuTorch() {
        assumeTrue(modelrt.runtime.ExecuTorchRuntime.canBound && org.example.project.components.terminal.conversion.ModelConversions.runtimeMissing(org.example.project.components.terminal.conversion.ModelFile.PTE) == null)
        val pte = File(VInterp.amp(), "models/ptdPte/wi-threads/wi-threads.pte").apply { parentFile.mkdirs(); writeBytes(WithInterpreterTest::class.java.getResource("/packs.pte")!!.readBytes()) }
        fun InteractionModel.threads() = use { it.run(FloatArray(10)); (it.getStatus() as Map<*, *>)["threads"] }
        val own = initModelOptimized(pte).threads()
        assertEquals(1, initModelOptimized(pte, "--threads", "1").threads())
        assertEquals(1, initModelBounded(pte, "--threads=1").threads())
        assertEquals(1, withInterpreter("--threads", "1") { initModelOptimized(pte).threads() })
        // One open already stays as it is, and the choice of one call is not the next one's
        initModelOptimized(pte, "--threads", "1").use { open -> assertSame(open, initModelOptimized(pte)); assertEquals(1, (open.getStatus() as Map<*, *>)["threads"]) }
        assertEquals(own, initModelOptimized(pte).threads())
    }

    @Test
    fun aModelOpenedByItselfCanBeOnTheGpu() {
        assumeGpu()
        JavaFixtures.model("wi-open-gpu")
        vektor.initModel("wi-open-gpu", "--gpu").use {
            it.predict(text)
            assertEquals(listOf(true), gpuSessions("wi-open-gpu"))
            assertEquals("the choice was the model's", Engine(), Engine.current)
        }
    }

    @Test
    fun terminateAndTheLogAreFunctionsToo() {
        JavaFixtures.model("wi-end")
        val lines = java.util.concurrent.CopyOnWriteArrayList<String>()
        vektor.onLog { lines += it }
        try {
            withInterpreter { log("hello") }
        } finally {
            vektor.onLog(null)
        }
        assertTrue(lines.toString(), "hello" in lines)
        vektor.initModel("wi-end")
        assertTrue(vektor.terminate("all") >= 1)
        assertEquals(emptyList<Boolean>(), gpuSessions("wi-end"))
    }

    @Test
    fun aSessionIsTerminatedByItsModelsName() {
        listOf("wi-name", "wi-name-2").forEach { JavaFixtures.model(it) }
        val one = vektor.initModel("wi-name")
        vektor.initModel("wi-name-2").use { other ->
            assertTrue(vektor.sessions().toString(), vektor.sessions().any { "onnx:wi-name " in it })
            assertEquals("the whole name, not its beginning", 0, vektor.terminate("wi-nam"))
            assertEquals(1, vektor.terminate("WI-name"))
            assertTrue("closed", runCatching { one.predict(text) }.isFailure)
            assertTrue(other.predict(text) in JavaFixtures.labels)
            assertEquals("nothing of it is open any more", 0, vektor.terminate("wi-name"))
            val id = vektor.sessions().single { "wi-name-2" in it }.substringBefore(' ')
            assertEquals("its #id as before", 1, vektor.terminate(id))
        }
    }

    /** `val x by` an ort block: a model or an answer at once, `.lazy` anything at its first use, a job's value once it is there */
    @Test
    fun ortBlocksAreDelegates() {
        JavaFixtures.model("wi-by")
        withInterpreter {
            val model by ortStatic("wi-by") { initModel("wi-by") }
            assertEquals("open at its line", 1, gpuSessions("wi-by").size)
            assertTrue(model.predict(text) in JavaFixtures.labels)
            assertEquals(1, ortScopes.free("wi-by"))

            var ran = 0
            val later by ortStatic("wi-by").lazy { ran++; initModel("wi-by") }
            assertEquals(emptyList<Boolean>(), gpuSessions("wi-by"))
            assertTrue(later.predict(text) in JavaFixtures.labels && later.predict(text) in JavaFixtures.labels)
            assertEquals(1, ran)
            assertEquals("the static block has it", 1, ortScopes.free("wi-by"))

            val label by ortClosable("one").lazy { initModel("wi-by").predict(text) }
            assertTrue(label in JavaFixtures.labels)
            assertEquals("closed with its block", emptyList<Boolean>(), gpuSessions("wi-by"))
            val answer by ortAsync("bg") { initModel("wi-by").predict(text) }
            assertEquals(label, answer)
            val held by ortRequired().lazy { 1 }
            val some by ortLimited("wi-by-some", 2).lazy { 2 }
            val plain by lazy { 3 }
            assertEquals(6, held + some + plain)

            val once by ortClosable("one") { initModel("wi-by").predict(text) }
            assertEquals(label, once)
            assertEquals("closed by its line", emptyList<Boolean>(), gpuSessions("wi-by"))
            val said: String? by ortStatic("wi-by") { initModel("wi-by").answer(text) }
            assertTrue(said.orEmpty(), label in said.orEmpty())
            assertEquals(1, ortScopes.free("wi-by"))
            val several by ortRequired { listOf(1, 2) }
            val number by ortLimited("wi-by-some", 2) { 4 }
            val yes by ortClosable { true }
            val vector by ortClosable { floatArrayOf(1f, 2f) }
            assertEquals(9f, several.sum() + number + vector[1], 0f)
            assertTrue(yes)
            // Kotlin's own delegate over a map's entries is still that one
            val port: Int by mapOf("port" to 8770)
            assertEquals(8770, port)
        }
    }

    /** initModel tests a model and marks it; openModel opens only what is marked, initModelForce whatever there is */
    @Test
    fun openModelTakesOnlyWhatInitModelMarked() {
        JavaFixtures.model("wi-mark")
        val refused = runCatching { vektor.openModel("wi-mark") }.exceptionOrNull()
        assertTrue("$refused", refused is ModelNotCheckedException && "initModel(\"wi-mark\")" in refused.message!!)
        vektor.initModelForce("wi-mark").use { assertTrue(it.predict(text) in JavaFixtures.labels) }
        assertTrue("force marks nothing", runCatching { vektor.openModel("wi-mark") }.isFailure)
        vektor.initModel("wi-mark").use { }
        vektor.openModel("wi-mark", "--threads", "2").use { assertTrue(it.predict(text) in JavaFixtures.labels) }
    }

    @Test
    fun aBlockOnTheGpuAnswersAsOnTheCpu() {
        assumeGpu()
        JavaFixtures.model("wi-gpu")
        val cpu = withInterpreter { initModel("wi-gpu").scores(text) }
        val gpu = withInterpreter("--gpu") {
            initModel("wi-gpu").scores(text).also { assertEquals(listOf(true), gpuSessions("wi-gpu")) }
        }
        assertEquals(cpu.keys, gpu.keys)
        cpu.forEach { (label, score) -> assertEquals(label, score.toDouble(), gpu.getValue(label).toDouble(), 1e-4) }
    }

    @Test
    fun theChoiceReachesABackgroundBlockAndEndsWithItsOwnBlock() {
        assumeGpu()
        JavaFixtures.model("wi-async")
        withInterpreter("--gpu") {
            assertEquals(listOf(true), ortAsync("bg") { initModel("wi-async").predict(text); gpuSessions("wi-async") }.await())
            withInterpreter { initModel("wi-async").predict(text); assertEquals("the inner block's own", listOf(false), gpuSessions("wi-async")) }
            initModel("wi-async").predict(text)
            assertEquals("the outer block's again", listOf(true), gpuSessions("wi-async"))
        }
    }
}
