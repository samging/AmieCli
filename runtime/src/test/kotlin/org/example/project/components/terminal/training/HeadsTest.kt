package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.modules.*
import kotlin.math.abs
import kotlin.test.*

/** The heads: what they learn, their settings, the search over them, their ONNX and their calibration */
class HeadsTest {
    private val rows = Topics.rows()
    private val x = rows.map { Topics.vector(it.text) }.toTypedArray()
    private val y = IntArray(rows.size) { Topics.LABELS.indexOf(rows[it].label) }

    @Test
    fun everyShapeLearnsTheTopics() {
        for ((hidden, activation) in listOf(emptyList<Int>() to "Relu", listOf(16) to "Relu", listOf(16, 8) to "Tanh")) {
            val net = DenseNet(Topics.DIM, hidden, 3, activation)
            val last = net.fit(x, y, epochs = 80)
            assertTrue(last.accuracy > 0.95, "$hidden ${last.accuracy}")
            assertTrue(net.history.last().loss < net.history.first().loss)
            assertEquals(1f, net.predictProbabilities(x[0]).sum(), 1e-4f)
            assertEquals(net.score(x, y).second, x.indices.count { net.predict(x[it]) == y[it] } / x.size.toDouble())
            // The softmax of the logits is the answer
            assertContentEquals(net.predictProbabilities(x[3]), DenseNet.softmax(net.logits(x[3])))
        }
        assertEquals(16, DenseNet(4, 16, 2).hiddenDim)
        assertEquals(4L * 2 + 2, DenseNet(4, 0, 2).parameters)
    }

    @Test
    fun theSameSeedGivesTheSameHead() {
        fun fitted(settings: FitSettings) = DenseNet(Topics.DIM, listOf(8), 3).also { it.fit(x, y, epochs = 5, settings = settings) }.copyWeights()
        val plain = fitted(FitSettings())
        fitted(FitSettings()).forEachIndexed { i, w -> assertContentEquals(plain[i], w) }
        for (other in listOf(FitSettings(weightDecay = 0.1f), FitSettings(dropout = 0.3f), FitSettings(labelSmoothing = 0.1f), FitSettings(schedule = "cosine"), FitSettings(warmupEpochs = 3)))
            assertFalse(plain[0].contentEquals(fitted(other)[0]), other.toString())
    }

    @Test
    fun earlyStoppingKeepsTheBestEpoch() {
        val net = DenseNet(Topics.DIM, listOf(8), 3)
        // Rows to watch whose labels are wrong: the better it learns, the worse they score
        val wrong = x to IntArray(y.size) { (y[it] + 1) % 3 }
        val kept = net.fit(x, y, epochs = 60, settings = FitSettings(patience = 4), monitor = wrong)
        assertNotNull(net.stoppedAt)
        assertEquals(net.keptEpoch, kept.epoch)
        assertEquals(net.stoppedAt!! - 4, net.keptEpoch)
        assertEquals(kept.monitorLoss!!, net.score(wrong.first, wrong.second).first, 1e-6)
    }

    @Test
    fun frozenLayersAndAnAnchorHoldTheWeights() {
        val net = DenseNet(Topics.DIM, listOf(8), 3)
        val start = net.copyWeights()
        net.fit(x, y, epochs = 5, settings = FitSettings(frozenLayers = 1))
        assertContentEquals(start[0], net.parameterArrays[0])
        assertFalse(start[2].contentEquals(net.parameterArrays[2]))
        fun moved(strength: Float): Double {
            net.loadWeights(start)
            net.fit(x, y, epochs = 30, settings = FitSettings(anchor = start, anchorStrength = strength))
            return net.parameterArrays[2].indices.sumOf { abs(net.parameterArrays[2][it] - start[2][it]).toDouble() }
        }
        assertTrue(moved(1f) < moved(0f) / 2)
    }

    @Test
    fun settingsThatMakeNoSenseAreRefused() {
        for (bad in listOf<() -> Any>({ FitSettings(weightDecay = 1f) }, { FitSettings(dropout = 0.99f) }, { FitSettings(labelSmoothing = -1f) }, { FitSettings(schedule = "wave") }, { FitSettings(patience = -1) }, { FitSettings(anchorStrength = -1f) }))
            assertFailsWith<IllegalArgumentException> { bad() }
        val net = DenseNet(Topics.DIM, emptyList(), 3)
        assertFailsWith<IllegalArgumentException> { net.fit(x, y.copyOf(3)) }
        assertFailsWith<IllegalArgumentException> { net.fit(x, y, settings = FitSettings(frozenLayers = 1)) }
        assertFailsWith<IllegalArgumentException> { net.loadWeights(emptyList()) }
    }

    @Test
    fun theRateFollowsItsSchedule() {
        assertEquals(1f, FitSettings().rateFactor(7, 10))
        val linear = FitSettings(schedule = "linear", warmupEpochs = 2)
        assertTrue(linear.rateFactor(1, 10) < linear.rateFactor(2, 10) && linear.rateFactor(2, 10) < 1f)
        assertEquals(1f, linear.rateFactor(3, 10))
        assertEquals(0.01f, linear.rateFactor(10, 10), 1e-6f)
        assertEquals(0.01f, FitSettings(schedule = "cosine").rateFactor(10, 10), 1e-6f)
    }

    @Test
    fun moreOutputsLeaveTheOldOnesAsTheyWere() {
        val net = DenseNet(Topics.DIM, listOf(6), 3).also { it.fit(x, y, epochs = 10) }
        val grown = net.withMoreOutputs(1) { FloatArray(6) { 0.5f } to -1f }
        assertEquals(4, grown.outputDim)
        net.logits(x[0]).forEachIndexed { i, v -> assertEquals(v, grown.logits(x[0])[i], 1e-6f) }
        assertFailsWith<IllegalArgumentException> { net.withMoreOutputs(1) { FloatArray(2) to 0f } }
    }

    @Test
    fun aHeadReadBackFromItsOnnxAnswersTheSame() {
        for ((hidden, activation) in listOf(emptyList<Int>() to "Relu", listOf(7) to "Relu", listOf(7, 5) to "Tanh")) {
            val net = DenseNet(Topics.DIM, hidden, 3, activation).also { it.fit(x, y, epochs = 5) }
            val read = OnnxHead.read(denseStackToOnnx(denseLayersOf(net), "embedding", "score", "t"))
            assertEquals(hidden, read.hidden)
            assertContentEquals(net.predictProbabilities(x[1]), read.toDenseNet().predictProbabilities(x[1]))
        }
        assertFails { OnnxHead.read("not a model".toByteArray()) }
    }

    @Test
    fun aSearchIsAGridOrADrawFromIt() {
        assertEquals(12, searchSpace().size)
        assertEquals(5, searchSpace(trials = 5).size)
        assertEquals(searchSpace(trials = 5), searchSpace(trials = 5))
        // Dropout is nothing to a linear head: it is there once
        assertEquals(1, searchSpace(hidden = listOf(emptyList()), learningRates = listOf(0.01), dropouts = listOf(0.0, 0.2)).size)
        assertFailsWith<IllegalArgumentException> { searchSpace(epochs = (1..20).toList()) }
        assertFailsWith<IllegalArgumentException> { searchSpace(hidden = emptyList()) }
        assertFailsWith<IllegalArgumentException> { searchSpace(trials = -1) }
    }

    @Test
    fun theRowsTheOtherHeadsDoubtAreSuspects() {
        val sure = floatArrayOf(0.9f, 0.1f)
        val doubted = floatArrayOf(0.05f, 0.95f)
        val found = findSuspects(listOf("a", "b"), intArrayOf(0, 0, 0, 1, 1), listOf(sure, sure, doubted, doubted, null), listOf("1", "2", "3", "4", "5"))
        assertEquals(listOf("3"), found.map { it.text })
        assertEquals("b", found.single().suggested)
        assertNull(findSuspects(listOf("a", "b"), intArrayOf(0, 0), listOf(sure, doubted), null).single().text)
    }

    @Test
    fun aTemperatureMakesTheScoresHonestAndChangesNoAnswer() {
        // Too sure: right two times in three, with scores near 1
        val logits = List(30) { floatArrayOf(6f, 0f, 0f) }
        val truth = IntArray(30) { if (it % 3 == 0) 1 else 0 }
        val t = Calibration.fitTemperature(logits, truth)
        assertTrue(t > 2, "$t")
        val before = Calibration.reliability(logits.map { Calibration.probabilities(it) }, truth).first
        val after = Calibration.reliability(logits.map { Calibration.probabilities(it, t) }, truth).first
        assertTrue(after < 0.05 && before > 0.25, "$before to $after")
        val net = DenseNet(Topics.DIM, emptyList(), 3).also { it.fit(x, y, epochs = 20) }
        val answers = x.map(net::predict)
        Calibration.fold(net, 3.0)
        assertEquals(answers, x.map(net::predict))
        assertEquals(1.0, Calibration.fitTemperature(emptyList(), IntArray(0)))
        assertEquals(0.0, Calibration.reliability(emptyList(), IntArray(0)).first)
    }

    @Test
    fun aGateKeepsWhatIsSure() {
        val p = List(10) { if (it < 6) floatArrayOf(0.95f, 0.05f) else floatArrayOf(0.55f, 0.45f) }
        val y = IntArray(10) { if (it < 7) 0 else 1 }
        val points = Calibration.selective(p, y)
        assertEquals(1.0, points.first().coverage)
        assertEquals(0.6, Calibration.suggestGate(points)!!.coverage, 1e-9)
        val analysis = Calibration.analyse(listOf("a", "b"), p, y, List(10) { "t$it" }, 2)
        assertEquals(2, analysis.mistakes.size)
        assertTrue(analysis.mistakes.all { it.label == "b" && it.answered == "a" })
        assertTrue(Calibration.describe(analysis).isNotEmpty())
        assertContentEquals(floatArrayOf(0.2f, 0.8f), Calibration.fromAnswers(listOf("a", "b"), listOf("b:0.8", "a:0.2")))
    }

    @Test
    fun theDescriptionOfAHead() {
        assertEquals("linear", Architecture(hidden = emptyList()).label)
        assertTrue(Architecture(hidden = listOf(16, 8), dropout = 0.2, patience = 5).label.startsWith("dense[16, 8]"))
        assertEquals("mine", Architecture(name = "mine").label)
        assertTrue("12" in Architecture().describe(12, 3))
        for (bad in listOf<() -> Any>({ Architecture(epochs = 0) }, { Architecture(hidden = listOf(0)) }, { BuildOptions(candidates = emptyList()) }, { BuildOptions(pickBy = "luck") }, { BuildOptions(validationFraction = 0.0) }))
            assertFailsWith<IllegalArgumentException> { bad() }
    }
}
