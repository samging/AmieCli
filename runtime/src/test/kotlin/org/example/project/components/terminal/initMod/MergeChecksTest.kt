package org.example.project.components.terminal.initMod

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.MergeChecks
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.integrations.amiePilot.Tensor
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
        fun same(a: Tensor, b: Tensor) = MergeChecks.difference("m", "o", a, b).same
        assertTrue(same(Tensor.of(floatArrayOf(100f, 1f)), Tensor.of(floatArrayOf(100.01f, 1f))))
        assertFalse(same(Tensor.of(floatArrayOf(100f, 1f)), Tensor.of(floatArrayOf(101f, 1f))))
        assertFalse(same(Tensor.of(floatArrayOf(Float.NaN)), Tensor.of(floatArrayOf(Float.NaN))))
        assertFalse(same(Tensor.of(floatArrayOf(1f, 2f), 2, 1), Tensor.of(floatArrayOf(1f, 2f), 1, 2)))
        assertFalse(same(Tensor.of(longArrayOf(1, 2)), Tensor.of(longArrayOf(1, 3))))
    }
}
