package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.sourceFile.*
import org.example.project.getDirectory
import java.io.File
import kotlin.test.*

/** Rows on their way into a build: csv files, what a lambda returns, the checks and the split */
class TrainingDataTest {
    private val dir = kotlin.io.path.createTempDirectory("training data").toFile()
    @AfterTest fun stop() { dir.deleteRecursively() }
    private fun csv(name: String, text: String) = File(dir, name).apply { writeText(text) }

    @Test
    fun quotesCommasAndLineBreaksOfACsv() {
        assertEquals(listOf(listOf("text", "label"), listOf("a, \"b\"\nc", "x"), listOf("d", "")), parseCsv("text,label\r\n\"a, \"\"b\"\"\nc\",x\nd,"))
        assertEquals(emptyList(), parseCsv(""))
        // Every line quoted whole, as some spreadsheets export it; a real single column stays one
        assertEquals(listOf(listOf("text", "label"), listOf("dirty floor", "clean")), unwrapQuotedLines(parseCsv("\"text,label\"\n\"dirty floor,clean\"")))
        assertEquals(listOf(listOf("text"), listOf("one, two")), unwrapQuotedLines(listOf(listOf("text"), listOf("one, two"))))
    }

    /** Excel's "CSV UTF-8" starts the file with a byte order mark, which is no part of the first column's name */
    @Test
    fun aByteOrderMarkIsNoPartOfTheHeader() {
        val bom = "\uFEFF"
        assertEquals(listOf("text", "label"), parseCsv(bom + "text,label\nhi,x").first())
        val queue = csv("queue.csv", bom + "text,label,guess,score,runner-up\nplay a song,music,lights,0.4,weather\n")
        assertEquals(listOf("music"), LabelQueue.rows(queue).map { it.label })
        assertEquals(listOf("play a song", "music"), LabelQueue.labeledIn(queue).single().take(2))
        assertEquals(DataStructure("text", "label"), DataSource.read(queue.path)!!.structure)
    }

    @Test
    fun theColumnsAreFoundByNameElseByWhatTheyHold() {
        assertEquals(DataStructure("sentence", "intent"), inferStructure(listOf("id", "sentence", "intent"), listOf(listOf("1", "a", "b"))))
        val rows = (1..8).map { listOf("$it", "a long sentence number $it", if (it % 2 == 0) "on" else "off") }
        assertEquals(DataStructure("said", "what"), inferStructure(listOf("n", "said", "what"), rows))
        assertNull(inferStructure(listOf("only"), rows))
        // Every value its own: no column can be a label
        assertNull(inferStructure(listOf("a", "b"), (1..9).map { listOf("x$it", "y$it") }))
    }

    @Test
    fun aSourceDescribesItselfAndRemembersItsTestFile() {
        val train = csv("train.csv", "text,label,n,share,ok\n" + (1..6).joinToString("\n") { "row $it,${if (it % 2 == 0) "on" else "off"},$it,0.$it,true" } + "\n,on,,,\n")
        val test = csv("test.csv", "text,label\nnew one,on\nother,dim\n")
        val source = DataSource.read(train.path)!!
        assertEquals(listOf("off", "on"), source.labels)
        assertEquals(6, source.samples().size)
        val info = source.info()
        for (part in listOf("int64", "float64", "bool", "7 entries, 0 to 6", "on 3", "6 non-null")) assertTrue(part in info, "$part in\n$info")
        source.relate(test.path)
        assertTrue("test file: test.csv (2 entries)" in source.info())
        // Read again later, it has its test file back
        assertEquals("test.csv", DataSource.read(train.path)!!.related?.name)
        assertTrue("test=test.csv" in source.toString())
        assertTrue((null as DataSource?).info().startsWith("No data"))
    }

    @Test
    fun whatCantBeReadIsNull() {
        assertNull(DataSource.read(File(dir, "gone.csv").path))
        assertNull(DataSource.read(csv("a.txt", "text,label\na,b").path))
        assertNull(DataSource.read(csv("header.csv", "text,label\n").path))
        assertNull(DataSource.read(csv("one.csv", "word\na\nb\n").path))
        assertNull(DataSource.quietSamples(File(dir, "a.txt")))
        assertEquals(listOf(LabeledText("a", "b")), DataSource.quietSamples(csv("quiet.csv", "text,label\na,b\n")))
        assertTrue("not found in" in DataSource.notFound("nothing.csv"))
    }

    @Test
    fun aFileFromElsewhereIsCopiedIntoAmpOnce() {
        val file = csv("outside-${System.nanoTime()}.csv", "text,label\na,b\n")
        assertFalse(DataSource.inAmp(file))
        val copy = DataSource.importIntoAmp(file)
        try {
            assertTrue(DataSource.inAmp(copy))
            assertEquals(copy, DataSource.importIntoAmp(copy))
            file.writeText("text,label\na,b\nc,d\n")
            assertEquals(file.readText(), DataSource.importIntoAmp(file).readText())
            assertTrue(file.name in DataSource.notFound(file.name.dropLast(6) + ".csv"))
        } finally { copy.delete() }
        file.delete()
        assertFailsWith<IllegalArgumentException> { DataSource.importIntoAmp(file) }
    }

    @Test
    fun aColumnOfASourceFile() {
        val file = csv("cols.csv", "a,b\n1, x \n2\n")
        assertEquals(2 to mapOf(0 to listOf("x"), 1 to listOf("")), readSourceFile(file.path, "b"))
        assertEquals(mapOf(0 to listOf("1", "x"), 1 to listOf("2")), readSourceFile(file.path).second)
        assertEquals(0, readSourceFile(file.path, "none").first)
        assertEquals(0, readSourceFile(csv("x.dat", "a").path).first)
        assertEquals(0, readSourceFile(File(dir, "gone").path).first)
        assertFailsWith<IllegalArgumentException> { SourceCsv(File(dir, "gone").path) }
    }

    @Test
    fun whatALambdaReturnsBecomesRows() {
        val pair = listOf(LabeledText("hi", "greeting"))
        assertEquals(pair, parseLabeledData(listOf("hi" to "greeting", " " to "greeting", listOf("one"), 7)))
        assertEquals(pair, parseLabeledData("hi" to "greeting"))
        assertEquals(pair, parseLabeledData(mapOf("greeting" to listOf("hi"))))
        assertEquals(pair, parseLabeledData(mapOf("greeting" to "hi")))
        assertEquals(pair, parseLabeledData(1 to mapOf(0 to listOf("hi", "ignored", "greeting"))))
        assertEquals(emptyList(), parseLabeledData(null))
    }

    @Test
    fun whatIsWrongWithRowsIsSaid() {
        assertTrue(checkVariability(Topics.rows()).ok)
        assertEquals(2, checkVariability(emptyList()).errors.size)
        val few = checkVariability(listOf(LabeledText("a", "x"), LabeledText("a", "y")))
        assertEquals(2, few.errors.size)
        assertTrue(few.warnings.any { "more than one label" in it } && few.warnings.any { "unique" in it }, few.toString())
        assertTrue(checkVariability((1..60).map { LabeledText("t$it", "x") } + (1..5).map { LabeledText("u$it", "y") }).warnings.any { "imbalanced 12" in it })
        assertNotNull(checkEmbeddingSpread(List(3) { floatArrayOf(1f, 2f) }))
        assertNull(checkEmbeddingSpread(listOf(floatArrayOf(1f), floatArrayOf(2f))))
        assertNull(checkEmbeddingSpread(emptyList()))
    }

    @Test
    fun aSplitHasEveryLabelOnBothSidesAndComesOutTheSame() {
        val y = IntArray(23) { if (it < 20) 0 else 1 }
        val (train, held) = stratifiedSplit(y)
        assertEquals(y.indices.toSet(), (train + held).toSet())
        assertEquals(23, train.size + held.size)
        assertEquals(setOf(0, 1), held.map { y[it] }.toSet())
        assertEquals(train to held, stratifiedSplit(y))
        assertFailsWith<IllegalArgumentException> { stratifiedSplit(y, 1.0) }
        val folds = stratifiedFolds(y, 3)
        assertEquals(setOf(0, 1, 2), folds.toSet())
        assertEquals(3, (20..22).map { folds[it] }.toSet().size)
        assertFailsWith<IllegalArgumentException> { stratifiedFolds(y, 1) }
    }

    @Test
    fun rowsThatCantBeLearnedFromAreDroppedWithTheirReason() {
        val raw = Topics.rows() + listOf(
            LabeledText("", "lights"), LabeledText("something", ""), LabeledText("!!", "lights"), LabeledText("x", "lights"),
            LabeledText("LAMP in the hall", "Lights"), LabeledText("both", "lights"), LabeledText("both", "weather"),
        )
        val result = Preprocessor.run(raw)
        assertTrue(result.ok, result.errors.toString())
        assertEquals(30, result.samples.size)
        assertEquals(setOf("empty text", "empty label", "no letters or digits in the text", "a single character", "repeated row"), result.dropped.map { it.reason }.filter { "majority" !in it }.toSet())
        assertEquals(2, result.dropped.count { "no majority" in it.reason })
        assertTrue(result.notes.any { it == "label 'Lights' read as 'lights'" }, result.notes.toString())
        assertTrue(result.lines().any { it.startsWith("dropped 1 row: repeated row · \"LAMP") })
        assertTrue(result.lines(examples = false).none { "LAMP" in it })
    }

    @Test
    fun swappedColumnsAndTooFewRowsStopABuild() {
        val swapped = Preprocessor.run(Topics.rows().map { LabeledText(it.label, it.text) })
        assertTrue("swapped" in swapped.errors.single())
        assertTrue(Preprocessor.run(emptyList()).errors.single().startsWith("no labeled rows"))
        assertTrue(Preprocessor.run(listOf(LabeledText("?", "a"))).errors.single().startsWith("nothing is left"))
        assertTrue(Preprocessor.run(Topics.rows().take(12)).errors.single().contains("'lights' has 2 rows"))
        // A model that keeps no texts names no label that may be one
        val secret = "please call my doctor about the results of the blood test I took last week"
        val long = Preprocessor.run(Topics.rows() + (1..6).map { LabeledText("$it more", secret) }, keepTexts = false)
        assertFalse(long.ok)
        assertTrue(long.lines(examples = false).none { secret in it }, long.lines(false).toString())
    }
}
