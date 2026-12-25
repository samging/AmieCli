package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.metrics.*
import org.example.project.components.terminal.window.controller.models.*
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.util.*
import java.io.File
import kotlin.test.*

/** Scores and the charts, words and caches around them */
class MetricsTest {
    private val labels = listOf("a", "b", "c")
    private val truth = intArrayOf(0, 0, 0, 1, 1, 0)
    private val answers = intArrayOf(0, 0, 1, 1, 0, 1)
    private val run = computeMetrics(labels, truth, answers, 10, emptyList(), intervals = true)

    @Test
    fun theScoresOfAKnownConfusion() {
        assertEquals(3 / 6.0, run.accuracy)
        assertEquals(listOf(listOf(2, 2, 0), listOf(1, 1, 0), listOf(0, 0, 0)), run.confusion)
        run.labels.getValue("a").let { a -> assertEquals(2 / 3.0, a.precision); assertEquals(0.5, a.recall); assertEquals(4 / 7.0, a.f1, 1e-9); assertEquals(4, a.support) }
        assertEquals((4 / 7.0 + 0.4 + 0) / 3, run.macroF1, 1e-9)
        // The label with neither rows nor answers doesn't pull a check of the others down
        assertEquals((4 / 7.0 + 0.4) / 2, computeMetrics(labels, truth, answers, 0, emptyList(), presentOnly = true).macroF1, 1e-9)
        assertEquals(0.0, computeMetrics(labels, IntArray(0), IntArray(0), 0, emptyList()).accuracy)
        assertEquals(listOf(MixUp("a", "b", 2, 0)), mixUps(run))
        assertEquals(emptyList(), mixUps(null))
    }

    @Test
    fun theRangeOfAScoreHoldsItAndComesOutTheSame() {
        val (accuracy, f1) = ScoreIntervals.of(3, truth, answers)!!
        assertTrue(run.accuracy in accuracy.low..accuracy.high && accuracy.spread)
        assertEquals(run.accuracyRange to run.macroF1Range, accuracy to f1)
        assertFalse(ScoreIntervals.of(2, intArrayOf(0, 1), intArrayOf(0, 1))!!.first.spread)
        assertNull(ScoreIntervals.of(2, IntArray(0), IntArray(0)))
    }

    @Test
    fun theDiagnosticsNameWhatIsWeak() {
        assertTrue(Diagnostics.aboutValidation(labels, truth).single().startsWith("the validation has only 6 rows"))
        assertTrue("'c'" in "'" + Diagnostics.aboutValidation(labels, truth + truth).single().substringAfter("rows: ").substringBefore(";") + "'")
        val about = Diagnostics.aboutModel(run, labels, 1.0)
        assertEquals(3, about.size, about.toString())
        assertTrue("memorises" in about[0] && "always answering 'a'" in about[1] && "taken for 'a' (1 of 2 rows)" in about[2])
    }

    @Test
    fun rowsThatRepeatATrainingRow() {
        val v = listOf(floatArrayOf(1f, 0f, 0f, 0f, 0f), floatArrayOf(0f, 1f, 0f, 0f, 0f))
        val found = LeakageCheck.find(listOf("Hi there!", "lamp"), listOf("hi there", "light", "rain"), "rows", "a training row", true, v, listOf(v[0], floatArrayOf(0.05f, 1f, 0f, 0f, 0f), floatArrayOf(0f, 0f, 1f, 0f, 0f)))
        assertEquals(1 to 1, found.exact to found.near)
        assertEquals(listOf("Hi there!", "lamp"), found.pairs.map { it.training })
        assertTrue(found.warning!!.startsWith("2 of 3 rows repeat a training row"))
        val none = LeakageCheck.find(listOf("a"), listOf("b", "?"), "rows", "one", false)
        assertNull(none.warning)
        assertFalse(LeakageCheck.same("!", "?"))
        // Rows held out of what it learned are looked for among the new rows only
        assertEquals(0, LeakageCheck.find(listOf("a1"), listOf("b1"), "rows", "one", true, alsoLearned = listOf("b1"), fromLearned = setOf(0)).repeated)
        assertEquals(1, LeakageCheck.find(listOf("a1"), listOf("b1"), "rows", "one", true, alsoLearned = listOf("b1")).exact)
    }

    @Test
    fun theChartsLineUp() {
        val bars = AsciiCharts.bars(listOf(Triple("one", 0.5, ""), Triple("another", 2.0, "note")), width = 10)
        assertEquals("one     █████░░░░░ 0.500", bars[0])
        assertEquals("another ██████████ 2.000  note", bars[1])
        assertEquals(emptyList(), AsciiCharts.bars(emptyList()))
        val series = AsciiCharts.series(listOf("x" to listOf(0.0, 1.0), "y" to listOf(1.0, 1.0)), height = 5, xLabels = listOf("e1", "e20"))
        assertTrue(series.first().startsWith("1.00 ┤○") && series.first().endsWith("◆") && "e20" in series[6], series.joinToString("\n"))
        assertEquals("(nothing to draw)", AsciiCharts.series(emptyList()).single())
        assertEquals(1, AsciiCharts.series(listOf("x" to listOf(0.4))).count { '●' in it && '┤' in it })
        val grid = AsciiCharts.grid(listOf("a", "a very long label name"), listOf(listOf(3, 0), listOf(1, 2)))
        assertTrue("█✓3" in grid[2] && "a very long l…" in grid[3], grid.joinToString("\n"))
        assertEquals(1, grid.subList(2, 4).map { it.length }.distinct().size)
    }

    @Test
    fun aQueueRowAsItIsSaid() {
        assertEquals(QueueGuess(true, "Answers it 0.9"), queueGuess(LabelQueue.Row("t", "Lights", "lights", "0.9")))
        assertEquals(QueueGuess(false, "Guessed a"), queueGuess(LabelQueue.Row("t", "", "a")))
        assertNull(queueGuess(LabelQueue.Row("t", "b")))
        assertTrue("no texts yet" in queueLines("m", "f.csv", emptyList()).single())
        val lines = queueLines("m", "f.csv", listOf(LabelQueue.Row("two\nlines " + "x".repeat(80), ""), LabelQueue.Row("b", "a")))
        assertTrue(lines[1].startsWith("  ·  two lines xxx") && lines[1].endsWith("…"), lines.toString())
    }

    @Test
    fun theQueueKeepsWhatAPersonLabeled() {
        val file = File.createTempFile("queue", ".csv")
        try {
            LabelQueue.write(file, listOf(LabelPick("say \"hi\", now", "a", 0.51, "b", 0.02), LabelPick("plain", "b", 0.6, null, 0.2)), kept = listOf(listOf("old", "a")))
            assertEquals(listOf("old", "say \"hi\", now", "plain"), LabelQueue.rows(file).map { it.text })
            assertEquals("0.510", LabelQueue.rows(file)[1].score)
            LabelQueue.setLabel(file, "PLAIN", "c")
            LabelQueue.setLabel(file, "never seen", "a", "b", 0.3)
            LabelQueue.setLabel(file, "never seen either", null)
            assertEquals(listOf("never seen", "old", "plain"), LabelQueue.labeledIn(file).map { it[0] })
            LabelQueue.setLabel(file, "old", null)
            assertEquals(2, LabelQueue.labeledIn(file).size)
            LabelQueue.remove(file, "Old")
            assertEquals(1, LabelQueue.addRows(file, listOf(LabelQueue.Row("PLAIN", ""), LabelQueue.Row("more", ""), LabelQueue.Row(" ", ""))))
            assertEquals(4, LabelQueue.rows(file).size)
            file.writeText("word\nx\n")
            assertEquals(emptyList(), LabelQueue.rows(file)); assertEquals(emptyList(), LabelQueue.labeledIn(file))
        } finally { file.delete() }
        assertEquals(emptyList(), LabelQueue.rows(file)); assertEquals(emptyList(), LabelQueue.labeledIn(file))
    }

    @Test
    fun theClosestCallsArePickedAndNoneTwice() {
        val net = DenseNet(2, emptyList(), 2).also { it.loadWeights(listOf(floatArrayOf(1f, 0f, 0f, 1f), floatArrayOf(0f, 0f))) }
        val vectors = listOf(floatArrayOf(1f, 1f), floatArrayOf(1.01f, 1f), floatArrayOf(5f, 0f), floatArrayOf(1f, 2f), floatArrayOf(2f, 0.5f))
        val texts = listOf("even", "even too", "sure", "near", "wide")
        assertEquals(listOf("even", "near", "wide"), LabelQueue.pick(texts, vectors, net, listOf("a", "b"), 3).map { it.text })
        assertEquals(emptyList(), LabelQueue.pick(texts, vectors, net, listOf("a", "b"), 0))
        val diverse = LabelQueue.pick(texts, vectors, net, listOf("a", "b"), 2, PickStrategy.DIVERSE).map { it.text }
        assertEquals(listOf("even", "sure"), diverse)
        assertEquals(4, LabelQueue.pick(texts, vectors, net, listOf("a", "b"), Int.MAX_VALUE, PickStrategy.DIVERSE).size)
    }

    @Test
    fun vectorsAreKeptPerEncoderAndSurviveACutFile() {
        val encoder = kotlin.io.path.createTempDirectory("encoder").toFile().also { File(it, "model.onnx").writeText("none") }
        val cache = File(EmbeddingCache.root, EmbeddingCache.key(encoder))
        try {
            val store = EmbeddingCache.of(encoder.path)
            store.put(listOf("a", "b"), listOf(floatArrayOf(1f, 2f), floatArrayOf(3f, 4f)))
            store.put(listOf("b", "c"), listOf(floatArrayOf(9f, 9f), floatArrayOf(5f, 6f)))
            val got = store.get(listOf("c", "none", "b"))
            assertContentEquals(floatArrayOf(5f, 6f), got[0]); assertNull(got[1]); assertContentEquals(floatArrayOf(3f, 4f), got[2])
            assertTrue(EmbeddingCache.describe().any { "3 vectors of ${encoder.name}" in it })
            // A write cut short by a crash: the whole records are read, the rest dropped
            val file = File(cache, "vectors.bin")
            file.appendBytes(ByteArray(7))
            store.forget()
            assertEquals(3, store.size)
            assertEquals(0, (file.length() - 12) % 40)
            assertFalse(file.readBytes().toString(Charsets.ISO_8859_1).contains("none"))
            // Another width, another encoder: it starts again
            store.put(listOf("d"), listOf(floatArrayOf(1f, 2f, 3f)))
            assertEquals(1, store.size)
            file.writeText("something else entirely")
            store.forget()
            assertEquals(0, store.size)
            assertFailsWith<IllegalArgumentException> { store.put(listOf("a"), emptyList()) }
            // Everything there: the encoder, which doesn't exist, isn't asked
            store.put(listOf("x"), listOf(floatArrayOf(7f)))
            val embedder = EncoderEmbedder(encoder.path, cache = true)
            assertContentEquals(floatArrayOf(7f), embedder.embed(listOf("x")) { _, _ -> }.single())
            assertEquals(1, embedder.fromCache)
            assertTrue(EmbeddingCache.sizeOnDisk() > 0 && EmbeddingCache.clear() > 0)
            assertTrue("nothing cached" in EmbeddingCache.print().single())
        } finally { encoder.deleteRecursively() }
    }

    @Test
    fun aFileIsReadAgainOnlyWhenItChanged() {
        val file = File.createTempFile("stamped", ".txt").apply { writeText("one") }
        try {
            val reads = StampedReads<String>(capacity = 10) { it.length.toLong() }
            var made = 0
            fun read() = reads.read(file) { made++; it.readText() }
            assertSame(read(), read())
            file.writeText("three")
            assertEquals("three", read().value)
            assertEquals(2, made)
            // Past what it may weigh the oldest goes, never the newest
            reads.read(emptyList<File>() + file, "big") { "x".repeat(50) }
            assertNull(reads.last(file.path)); assertNotNull(reads.last("big"))
        } finally { file.delete() }
        assertNull(stampOf(file))
    }

    @Test
    fun theTrainingKitsSmallTools() {
        assertContentEquals(floatArrayOf(1.5f, -2f), decodeFloats(encodeFloats(floatArrayOf(1.5f, -2f))))
        assertNull(decodeFloats("%%"))
        assertNull(meanVector(emptyList())); assertContentEquals(floatArrayOf(2f), meanVector(listOf(floatArrayOf(1f), floatArrayOf(3f))))
        assertEquals(10, spreadSample((0 until 100).toList(), 10).distinct().size)
        assertEquals(listOf(1, 2), spreadSample(listOf(1, 2), 10))
        assertEquals("lights", nearLabel("light", listOf("weather", "lights"))); assertEquals("weather", nearLabel("wether", listOf("weather"))); assertNull(nearLabel("song", listOf("sun")))
        val weights = balancedWeights(intArrayOf(0, 0, 0, 1), 2)
        assertTrue(weights[1] > weights[0])
        val scored = listOf("x" to 0.7, "y" to 0.9).map { (n, a) -> CandidateResult(n, emptyList(), 1, 10, a, 1 - a, 1.0, 0.1, cvAccuracy = 1 - a, cvMacroF1 = a, cvSpread = 0.0) }
        assertEquals("y", pickBest(scored, "accuracy").architecture); assertEquals("x", pickBest(scored, "macroF1").architecture)
        assertEquals("x", pickBestByFolds(scored, "accuracy").architecture)
        assertContentEquals(floatArrayOf(2f, 3f), meanPooling(arrayOf(arrayOf(floatArrayOf(1f, 2f), floatArrayOf(3f, 4f)))))
        assertEquals("1m 5s", java.time.Duration.ofSeconds(65).short().replace("01m", "1m").replace("05s", "5s"))
    }
}
