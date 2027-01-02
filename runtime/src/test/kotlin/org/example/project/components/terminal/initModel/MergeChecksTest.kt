package org.example.project.components.terminal.initModel

import vektor.tensorOf
import vektor.floats
import vektor.shape
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.MergeChecks
import org.example.project.components.terminal.conversion.MergeDebug
import org.example.project.components.terminal.conversion.MergeRules
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.conversion.OnnxMerges
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.huggingFace.HfVerify
import org.example.project.components.terminal.window.controller.modules.DenseExport
import org.example.project.components.terminal.window.controller.modules.denseStackToOnnx
import java.io.File
import kotlin.random.Random
import kotlin.test.*

/** A merge is held against its record: the files by their bytes, the graph by what its models give */
class MergeChecksTest {
    private val dir = kotlin.io.path.createTempDirectory("merge-checks").toFile()
    private val before = MergedGraphs.amp
    private val folders = ModelFolders(File(dir, "amp"))

    @BeforeTest fun start() { MergedGraphs.amp = { folders.amp } }
    @AfterTest fun stop() { MergedGraphs.amp = before; dir.deleteRecursively() }

    private fun layer(from: Int, to: Int, seed: Int) = Random(seed).let { r ->
        DenseExport(FloatArray(from * to) { r.nextFloat() - 0.5f }, FloatArray(to) { r.nextFloat() * 0.1f }, from.toLong(), to.toLong(), "Softmax")
    }

    private fun graph(name: String, vararg layers: DenseExport) =
        File(dir, name).apply { parentFile.mkdirs(); writeBytes(denseStackToOnnx(layers.toList(), "input", "output", "fixture")) }

    private fun sha(file: File) = HfVerify.digest(file).sha256

    /** The chain a -> b: a stack of both layers is what their merge is. [second] is the layer the merged graph has for b's */
    private fun chain(second: Int = 2): MergedGraphs.Merged {
        val a = graph("a.onnx", layer(4, 3, 1))
        val b = graph("b.onnx", layer(3, 2, 2))
        val ab = graph("ab.onnx", layer(4, 3, 1), layer(3, 2, second))
        File(dir, "ab.json").writeText("""{"merged":{"file":"ab.onnx","sha256":"${sha(ab)}","how":"chain","nodes":4},"models":{
            "a":{"file":"${a.invariantSeparatorsPath}","sha256":"${sha(a)}","bytes":${a.length()},"inputs":{"input":{"name":"input"}},"outputs":{"output":{"name":null,"to":[{"model":"b","input":"input"}]}}},
            "b":{"file":"${b.invariantSeparatorsPath}","sha256":"${sha(b)}","bytes":${b.length()},"inputs":{"input":{"name":null,"from":{"model":"a","output":"output"}}},"outputs":{"output":{"name":"output"}}}}}""")
        return MergedGraphs.read(ab)!!
    }

    /** The chain a -> b with [keys] written into the record of the model [of], as a person does */
    private fun edited(of: String, keys: String): MergedGraphs.Merged {
        val m = chain()
        File(dir, "ab.json").let { r -> r.writeText(r.readText().replace("\"$of\":{\"file\"", "\"$of\":{$keys,\"file\"")) }
        return MergedGraphs.read(m.file)!!
    }

    /** [m] with its graphs taking one row each, `float[1, n]`, as most exports have it */
    private fun oneRow(m: MergedGraphs.Merged): MergedGraphs.Merged {
        // The name of the open size, and in as many bytes the size 1
        val open = byteArrayOf(0x12, 5) + "batch".toByteArray()
        val one = byteArrayOf(0x08, 0x81.toByte(), 0x80.toByte(), 0x80.toByte(), 0x80.toByte(), 0x80.toByte(), 0)
        var record = File(dir, "ab.json").readText()
        for (file in m.parts.map { it.file } + m.file) {
            val was = sha(file)
            file.writeBytes(file.readBytes().let { b -> var i = 0; while (i <= b.size - open.size) { if (b.copyOfRange(i, i + open.size).contentEquals(open)) { one.copyInto(b, i); i += open.size } else i++ }; b })
            record = record.replace(was, sha(file))
        }
        File(dir, "ab.json").writeText(record)
        return MergedGraphs.read(m.file)!!
    }

    private fun files(m: MergedGraphs.Merged) = m.parts.associate { it.key to it.file }

    private fun compare(m: MergedGraphs.Merged) = MergeChecks.compare(m, m.parts.associate { it.key to it.file })

    @Test
    fun `a chain answers as its models do one after another`() {
        val m = chain()
        assertNull(MergeChecks.changed(m))
        val compared = compare(m)
        assertNull(compared.problem)
        assertEquals("b" to "output", compared.outputs.single().let { it.model to it.name })
        assertTrue(compared.outputs.single().same, compared.toString())
    }

    @Test
    fun `other weights are told by what the graph gives`() {
        val compared = compare(chain(second = 9))
        assertNull(compared.problem)
        assertFalse(compared.outputs.single().same, compared.toString())
    }

    @Test
    fun `a merged file or a model that changed is told by its bytes`() {
        val m = chain()
        m.file.appendText("x")
        assertTrue("changed" in MergeChecks.changed(m)!!)
        assertEquals(listOf(null, null), MergeChecks.sources(m.parts, folders).map { it.problem })
        val a = m.parts.first().file
        val was = a.readBytes()
        a.appendText("x")
        assertTrue("has changed" in MergeChecks.sources(m.parts, folders).first().problem!!)
        a.delete()
        assertTrue("is gone" in MergeChecks.sources(m.parts, folders).first().problem!!)
        // The same bytes among the models stand in for it
        val moved = File(folders.root, "onnx/a/model.onnx").apply { parentFile.mkdirs(); writeBytes(was) }
        val found = MergeChecks.sources(m.parts, folders).first()
        assertEquals(Triple(moved.canonicalFile, true, null), Triple(found.file!!.canonicalFile, found.moved, found.problem))
    }

    @Test
    fun `without a model there is nothing to compare with`() {
        val m = chain()
        assertTrue("'b'" in MergeChecks.compare(m, mapOf("a" to m.parts.first().file)).problem!!)
    }

    @Test
    fun `last digits may differ, shapes, whole numbers and NaN may not`() {
        fun same(a: OnnxTensor, b: OnnxTensor) = MergeChecks.difference("m", "o", a, b).same
        assertTrue(same(tensorOf(floatArrayOf(100f, 1f)), tensorOf(floatArrayOf(100.01f, 1f))))
        assertFalse(same(tensorOf(floatArrayOf(100f, 1f)), tensorOf(floatArrayOf(101f, 1f))))
        assertFalse(same(tensorOf(floatArrayOf(Float.NaN)), tensorOf(floatArrayOf(Float.NaN))))
        assertFalse(same(tensorOf(floatArrayOf(1f, 2f), 2, 1), tensorOf(floatArrayOf(1f, 2f), 1, 2)))
        assertFalse(same(tensorOf(longArrayOf(1, 2)), tensorOf(longArrayOf(1, 3))))
    }

    @Test
    fun `debugParams go in where they were written, the rest comes over its wire`() {
        val m = edited("a", """"debugParams":{"one":[1,2,3,4],"named":{"input":[[1,2,3,4]]},"none":[]}""")
        assertEquals(mapOf("one" to listOf("a"), "named" to listOf("a"), "none" to listOf("a")), MergeDebug.sets(m))
        val one = MergeDebug.run(m, "one", files(m))
        assertNull(one.walk.problem)
        val (a, b) = one.walk.steps
        assertEquals("debugParams one" to listOf(1f, 2f, 3f, 4f), a.given.single().let { it.from to it.tensor.floats().toList() })
        assertEquals("output of a", b.given.single().from)
        assertContentEquals(a.gave.getValue("output").floats(), b.given.single().tensor.floats())
        assertTrue(one.compared.outputs.single().same, one.compared.toString())
        assertContentEquals(b.gave.getValue("output").floats(), MergeDebug.run(m, "named", files(m)).walk.steps[1].gave.getValue("output").floats())
        assertEquals("made up", MergeDebug.run(m, "none", files(m)).walk.steps[0].given.single().from)
        assertTrue("only \"one\"" in assertFailsWith<IllegalArgumentException> { MergeDebug.run(m, "two", files(m)) }.message!!)
    }

    @Test
    fun `a value in place of a wire's runs that model on it, and the merged graph is left out`() {
        val m = edited("b", """"debugParams":{"one":[[3,0,2.5]]}""")
        val run = MergeDebug.run(m, "one", files(m))
        assertEquals(listOf(3f, 0f, 2.5f), run.walk.steps[1].given.single().tensor.floats().toList())
        assertTrue("in place of what 'a' gives" in run.compared.problem!!, run.compared.problem)
    }

    @Test
    fun `debugParams that don't fit are answered with what does`() {
        fun problem(params: String) = edited("a", """"debugParams":{"one":$params}""").let { MergeDebug.run(it, "one", files(it)).walk.problem }.orEmpty()
        assertTrue("not 3 values" in problem("[1,2,3]"), problem("[1,2,3]"))
        assertEquals("debugParams \"one\" of 'a', input takes [any, 4], not 2 values", problem("[1,2]"))
        assertTrue("no input x; it takes input" in problem("""{"x":[1]}"""))
        assertTrue("not all of one length" in problem("[[1,2],[3]]"))
        assertTrue("no list of values" in problem("3"))
        assertTrue("no file" in problem("""{"input":"cat.png"}"""))
    }

    @Test
    fun `a matrix goes in at once where the rows are open, and row by row where the model takes one`() {
        val matrix = """"debugParams":{"one":[[1,2,3,4],[5,6,7,8],[0,0,1,0]]}"""
        val whole = edited("a", matrix).let { MergeDebug.debug(it, "one") }
        val rows = oneRow(edited("a", matrix)).let { MergeDebug.debug(it, "one") }
        for (seen in listOf(whole, rows)) {
            assertTrue(seen.passed, seen.toString())
            assertEquals(listOf(3L, 4L), seen["a"].given.getValue("input").shape)
            assertEquals(listOf(3L, 3L), seen["b"].given.getValue("input").shape)
            assertEquals(listOf(3L, 2L), seen["b"].gave.getValue("output").shape)
            assertTrue("input float32 [3, 4]:  (debugParams one)\n           1.0, 2.0, 3.0, 4.0\n           5.0, 6.0, 7.0, 8.0" in seen.toString(), seen.toString())
        }
        val (a, b) = listOf(whole, rows).map { it["b"].gave.getValue("output").floats() }
        a.indices.forEach { assertEquals(a[it], b[it], 1e-5f) }
    }

    @Test
    fun `rows that don't fit are told, and rules hold a matrix row by row`() {
        fun problems(params: String) = oneRow(edited("a", """"debugParams":{"one":$params}""")).let { MergeDebug.debug(it, "one") }.problems.toString()
        assertTrue("takes [1, 4], not 6 values written as [2, 3]; several rows go as a matrix" in problems("[[1,2,3],[4,5,6]]"), problems("[[1,2,3],[4,5,6]]"))
        val m = oneRow(edited("b", """"debugParams":{"one":[[3,0,2.5],[1,1,1]]},"checkRules":{
            "each row":{"params":"one","sum":1,"shape":[2,2]}, "turned":{"params":"one","equals":[[1,2,3,4]]}}"""))
        val results = MergeRules.check(m, files(m), MergeChecks.walk(m, files(m))).associate { it.name to it.problem }
        assertNull(results.getValue("each row"))
        assertEquals("output is [2, 2], not [1, 4]", results["turned"])
    }

    @Test
    fun `debug runs only on the files the record names`() {
        val m = edited("a", """"debugParams":{"one":[1,2,3,4]}""")
        val seen = vektor.debug(params = "one", groupedGraph = m.file)
        assertTrue(seen.passed && seen.toString() == MergeDebug.debug(m, "one").toString())
        assertEquals(listOf("a", "b"), seen.steps.map { it.model })
        assertTrue("only a, b" in assertFailsWith<IllegalArgumentException> { seen["c"] }.message!!)
        assertTrue("No merged graph" in assertFailsWith<IllegalArgumentException> { vektor.debug("one", "no-such-graph") }.message!!)
        m.file.appendText("x")
        assertTrue("has changed since it was merged" in assertFailsWith<IllegalStateException> { vektor.debug("one", m.file) }.message!!)
    }

    @Test
    fun `rules of the record are held against what its models give`() {
        val m = edited("b", """"debugParams":{"one":[[3,0,2.5]]},"checkRules":{
            "a probability":{"min":0,"max":1,"sum":1,"shape":[null,2]}, "on one":{"params":"one","output":"output","sum":1},
            "too small":{"max":0.1}, "misspelled":{"summ":1}, "of nothing":{"output":"output"}, "no params":{"params":"two","sum":1}, "no output":{"output":"x","sum":1},
            "no such place":{"argmax":7}, "other values":{"equals":[5,5]}}""")
        val results = MergeRules.check(m, files(m), MergeChecks.walk(m, files(m))).associate { it.name to it.problem }
        assertEquals(listOf(null, null), listOf(results["a probability"], results["on one"]))
        for ((name, said) in mapOf("too small" to "over 0.1", "misspelled" to "nothing a rule has", "of nothing" to "nothing that must hold", "no params" to "no debugParams \"two\"",
            "no output" to "it gives output", "no such place" to "not 7", "other values" to "not 5.0"))
            assertTrue(said in results.getValue(name).orEmpty(), "$name: ${results[name]}")
        // The wired output of the first model can have a rule too, which the merged graph doesn't show
        val wired = edited("a", """"checkRules":{"adds up":{"sum":1}}""")
        assertNull(MergeRules.check(wired, files(wired), MergeChecks.walk(wired, files(wired))).single().problem)
    }

    @Test
    fun `an edit that broke the record is said, and what was written stays when it is merged again`() {
        val m = edited("a", """"debugParams":{"one":[1,2,3,4]},"checkRules":{"r":{"sum":1}}""")
        assertNull(MergedGraphs.problem(m.file.path))
        assertEquals(m, MergedGraphs.at(File(dir, "ab.json").path).single())
        val again = File(dir, "again.json").apply { writeText("""{"merged":{},"models":{"a":{"file":"x","debugParams":{"one":[]}},"c":{"file":"y"}}}""") }
        OnnxMerges.carryOver(File(dir, "ab.json"), again)
        assertTrue(Regex("""\s""").replace(again.readText(), "").let { """"debugParams":{"one":[1,2,3,4]},"checkRules":{"r":{"sum":1}}""" in it && """"c":{"file":"y"}""" in it }, again.readText())
        File(dir, "ab.json").appendText(",")
        assertTrue("can't be read" in MergedGraphs.problem(m.file.path)!!)
    }
}
