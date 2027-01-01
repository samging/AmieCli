package org.example.project.components.terminal.initModel

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import modelrt.convert.MergedOnnx
import org.example.project.components.terminal.conversion.OnnxMerges
import org.example.project.components.terminal.conversion.OnnxMerges.How
import org.example.project.components.terminal.conversion.OnnxMerges.Part
import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** A merge happens only when initModelOptimized runs every model and the result, and its record tells the models apart */
class OnnxMergesTest {
    private val dir: File = Files.createTempDirectory("onnx-merges").toFile()
    private val out = File(dir, "out/ab.onnx")
    private val a = part("a.onnx", "aaa")
    private val b = part("sub/a.onnx", "bbb")
    private var joined = 0

    private fun part(path: String, text: String) = File(dir, path).let { it.parentFile.mkdirs(); it.writeText(text); Part(it.path, it) }

    private fun join(models: List<Path>, to: Path, how: How, keys: List<String>): MergedOnnx {
        joined++
        Files.writeString(to, models.joinToString("+") { Files.readString(it) })
        return MergedOnnx(to, listOf("x"), listOf("y"), emptyList(), 4, keys.withIndex().associate { (i, k) -> k to mapOf("order" to i + 1, "outputs" to mapOf("y" to mapOf("name" to null))) })
    }

    private fun merge(parts: List<Part> = listOf(a, b), to: File = out, how: How = How(), optim: (File) -> String? = { null }) =
        OnnxMerges.merge(parts, to, how, optim = { f -> optim(f).let { OnnxMerges.Ran(if (it == null) "executorch" else "", it) } }, join = ::join)

    @AfterTest
    fun cleanup() {
        dir.deleteRecursively()
    }

    @Test
    fun `the record has each model under a key of its own`() {
        val done = merge()
        assertEquals("aaa+bbb", done.model.readText())
        val record = Json.parseToJsonElement(done.record.readText()).jsonObject
        val models = record["models"]!!.jsonObject
        assertEquals(listOf("a", "a-2"), models.keys.toList())
        assertEquals(b.file.absolutePath, models["a-2"]!!.jsonObject["file"]!!.jsonPrimitive.content)
        assertTrue(models.values.map { it.jsonObject["sha256"] }.distinct().size == 2)
        assertEquals(listOf("ab.json", "ab.onnx"), out.parentFile.list()!!.sorted(), "nothing else is left")
        // Merged again with another: what it was made of comes along
        val again = merge(listOf(Part(out.path, out), a), File(dir, "out/more.onnx"))
        val nested = Json.parseToJsonElement(again.record.readText()).jsonObject["models"]!!.jsonObject["ab"]!!.jsonObject["models"]!!.jsonObject
        assertEquals(setOf("a", "a-2"), nested.keys)
    }

    @Test
    fun `nothing is merged when initModelOptimized fails on a model`() {
        val e = assertFailsWith<OnnxMerges.Refused> { merge { if (it == b.file) "it has a NonMaxSuppression" else null } }
        assertTrue("NonMaxSuppression" in e.message!! && b.name in e.message!!, e.message)
        assertEquals(0, joined)
        assertTrue(!out.exists())
    }

    @Test
    fun `a merged model initModelOptimized fails on is not kept, and what was there stays`() {
        out.parentFile.mkdirs()
        out.writeText("mine")
        assertFailsWith<OnnxMerges.Refused> { merge() }
        assertEquals(0, joined, "a file there already is said before anything is tried")
        val e = assertFailsWith<OnnxMerges.Refused> { merge(how = How(overwrite = true)) { if (it.name == "ab.onnx") "no" else null } }
        assertTrue("not kept" in e.message!!)
        assertEquals("mine", out.readText())
        assertEquals(listOf("ab.onnx"), out.parentFile.list()!!.toList())
        merge(how = How(overwrite = true))
        assertEquals("aaa+bbb", out.readText())
        assertFailsWith<OnnxMerges.Refused> { merge(to = a.file, how = How(overwrite = true)) }
        assertEquals("aaa", a.file.readText())
    }
}
