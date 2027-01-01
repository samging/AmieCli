package org.example.project.components.terminal.initModel

import java.io.File
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import org.example.project.components.terminal.conversion.MergeTemplate
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.conversion.OnnxMerges

/** What onnx merge made is listed wherever it was put, for as long as it is there. */
class MergedGraphsTest {
    private val dir = kotlin.io.path.createTempDirectory("merged-graphs").toFile()
    private val before = MergedGraphs.amp

    @BeforeTest fun start() { MergedGraphs.amp = { File(dir, "amp") } }
    @AfterTest fun stop() { MergedGraphs.amp = before; dir.deleteRecursively() }

    private fun merged(path: String, vararg parts: String, file: String = File(path).name): File = File(dir, path).also { model ->
        model.parentFile.mkdirs()
        model.writeText("graph")
        File(model.parentFile, model.nameWithoutExtension + ".json").writeText(
            """{"merged":{"file":"$file","how":"parallel","nodes":7,"initModelOptimized":"executorch","createdAt":"2026-12-25T10:00:00Z"},"models":{${parts.joinToString(",") { "\"$it\":{\"file\":\"/m/$it.onnx\"}" }}}}""",
        )
    }

    @Test
    fun `one put anywhere is remembered with the models in it`() {
        val both = merged("elsewhere/both.onnx", "a", "b")
        assertEquals(emptyList(), MergedGraphs.all(), "not known yet")
        assertTrue(MergedGraphs.remember(both) && MergedGraphs.remember(both))
        val m = MergedGraphs.all().single()
        assertEquals("both" to "parallel", m.name to m.how)
        assertEquals(listOf("a" to "/m/a.onnx", "b" to "/m/b.onnx"), m.parts.map { it.key to it.file.invariantSeparatorsPath })
        assertEquals(7 to "executorch", m.nodes to m.runtime)
        assertEquals(both.absoluteFile, MergedGraphs.named("both").single().file)
        both.delete()
        assertEquals(emptyList(), MergedGraphs.all(), "gone with its file")
    }

    @Test
    fun `a record from before the call was renamed still says its runtime`() {
        val old = merged("x/old.onnx", "a", "b")
        File(old.parentFile, "old.json").apply { writeText(readText().replace("initModelOptimized", "initModOptim")) }
        assertEquals("executorch", MergedGraphs.read(old)!!.runtime)
    }

    @Test
    fun `its record is shown to fill in, one of before the keys were too`() {
        val chain = merged("x/chain.onnx", "left", "right")
        val record = File(chain.parentFile, "chain.json")
        record.writeText("""{"merged":{"file":"chain.onnx","how":"chain","nodes":4,"inputs":["x float[1, 4]"],"initModOptim":"executorch"},"models":{
            "left":{"file":"/m/left.onnx","debugParams":{"mine":[[1,2]]},"checkRules":{"r":{"sum":1}}},
            "right":{"file":"/tmp/dummy-merge/right.onnx","sha256":"3047b1c5","bytes":238,"initModOptim":"executorch","order":2,"prefix":"m2_","nodes":{"first":2,"count":2},
                "inputs":{"features":{"name":null,"type":"float[1, 3]","from":{"model":"left","output":"features"}}},"outputs":{"scores":{"name":"m2_scores","type":"float[1, 2]"}}}}}""")
        val before = record.readText()
        val m = MergedGraphs.read(chain)!!
        assertEquals("""
            "right": {
                "file": "/tmp/dummy-merge/right.onnx",
                "sha256": "3047b1c5",
                "bytes": 238,
                "initModelOptimized": "executorch",
                "order": 2,
                "prefix": "m2_",
                "nodes": { "first": 2, "count": 2 },
                "inputs": {
                    "features": { "name": null, "type": "float[1, 3]", "from": { "model": "left", "output": "features" } }
                },
                "outputs": {
                    "scores": { "name": "m2_scores", "type": "float[1, 2]" }
                },
                "debugParams": { "one": [] },
                "checkRules": {}
            }""".trimIndent(), MergeTemplate.of(m, "right"))
        assertTrue("\"debugParams\": { \"mine\": [[1, 2]] }" in MergeTemplate.of(m, "left"), "what was written stays")
        assertTrue("left, right" in assertFailsWith<IllegalArgumentException> { MergeTemplate.of(m, "middle") }.message!!)
        assertEquals(before, record.readText(), "shown, not written")
        // The whole of it is a record again
        record.writeText(MergeTemplate.of(m))
        val again = MergedGraphs.read(chain)!!
        assertEquals(listOf(setOf("mine"), setOf("one")), again.parts.map { it.debugParams.keys })
        assertEquals(m.parts.last().inputs to "executorch", again.parts.last().inputs to again.runtime)
    }

    @Test
    fun `models of one name in several merges stay apart`() {
        val inner = """"models":{"left":{"file":"/deep/left.onnx"},"right":{"file":"/deep/right.onnx"}}"""
        val outer = merged("x/outer.onnx", "left")
        File(outer.parentFile, "outer.json").writeText("""{"merged":{"file":"outer.onnx"},"models":{"left":{"file":"/m/left.onnx"},"right":{"file":"/m/right.onnx",$inner}}}""")
        merged("x/other.onnx", "right", "left")
        val parts = MergedGraphs.read(outer)!!.parts
        assertEquals(listOf("/m/left.onnx", "/m/right.onnx"), parts.map { it.file.invariantSeparatorsPath })
        assertEquals(listOf(emptyList(), listOf("/deep/left.onnx", "/deep/right.onnx")), parts.map { p -> p.parts.map { it.file.invariantSeparatorsPath } })
        assertEquals(listOf("/m/right.onnx", "/m/left.onnx"), MergedGraphs.read(File(dir, "x/other.onnx"))!!.parts.map { it.file.invariantSeparatorsPath })
        assertEquals(listOf("right", "right-2", "right-2-2"), OnnxMerges.keys(listOf("a/right.onnx", "b/right.onnx", "right-2.onnx").map { OnnxMerges.Part(it, File(it)) }))
    }

    @Test
    fun `one among AMP's models is found by its record, once`() {
        val inAmp = merged("amp/models/onnx/pair/pair.onnx", "a", "b", "c")
        assertEquals(3, MergedGraphs.all().single().parts.size)
        MergedGraphs.remember(inAmp)
        assertEquals(1, MergedGraphs.all().size)
    }

    @Test
    fun `a model that isn't a merge is left out`() {
        val plain = File(dir, "amp/models/onnx/plain/model.onnx").apply { parentFile.mkdirs(); writeText("graph") }
        assertFalse(MergedGraphs.remember(plain))
        File(plain.parentFile, "model.json").writeText("""{"architectures":["ResNet"]}""")
        assertNull(MergedGraphs.read(plain))
        assertFalse(MergedGraphs.remember(merged("x/renamed.onnx", "a", file = "other.onnx")), "a record of another file")
        assertEquals(emptyList(), MergedGraphs.all())
        assertFalse(File(dir, "amp/merges.json").exists())
    }

    /** A merge with a SHA-256 of its own in its record, and its weights beside it */
    private fun whole(path: String, sha: String) = merged(path, "a", "b").also { model ->
        OnnxMerges.recordOf(model).let { it.writeText(it.readText().replace("\"how\"", "\"sha256\":\"$sha\",\"how\"")) }
        File(model.path + "_data").writeText("weights")
    }

    @Test
    fun `one merged elsewhere is kept among the models`() {
        val out = whole("out/both.onnx", "1")
        val kept = MergedGraphs.keep(out)!!
        assertEquals(File(dir, "amp/models/onnx/both").canonicalFile, kept.file.parentFile.canonicalFile)
        assertEquals(listOf("both.json", "both.onnx", "both.onnx_data"), kept.file.parentFile.list()!!.sorted())
        MergedGraphs.remember(out)
        assertEquals(listOf(kept), MergedGraphs.all(), "listed once, where the models are")
        assertEquals(kept, MergedGraphs.keep(out), "the same merge isn't kept twice")
        assertEquals("both-2", MergedGraphs.keep(whole("other/both.onnx", "2"))!!.name, "a name taken stays with its model")
        assertEquals("3", MergedGraphs.keep(whole("third/both.onnx", "3"), replace = true)!!.also { assertEquals("both", it.name) }.sha256)
        assertEquals(listOf("both", "both-2"), File(dir, "amp/models/onnx").list()!!.sorted(), "nothing else is left")
        assertNull(MergedGraphs.keep(File(dir, "plain.onnx").apply { writeText("x") }))
    }

    /** onnx merge tries the merged graph on ExecuTorch before it is kept, which leaves its program in ptdPte/both */
    @Test
    fun `what was converted from a merge doesn't take its name`() {
        fun converted(name: String, sha: String) = File(dir, "amp/models/ptdPte/$name/$name.pte.conversion.json").apply { parentFile.mkdirs(); writeText("""{"sourceFiles":[{"sha256":"$sha"}]}""") }
        val own = converted("both", "sha-1")
        assertEquals("both", MergedGraphs.keep(whole("out/both.onnx", "sha-1"))!!.name)
        converted("both", "sha-2")
        assertEquals("both", MergedGraphs.keep(whole("out/both.onnx", "sha-2"), replace = true)!!.name)
        assertTrue(own.isFile)
        converted("other", "sha-9")
        assertEquals("other-2", MergedGraphs.keep(whole("out/other.onnx", "sha-3"))!!.name, "another model's program does")
        assertTrue(MergedGraphs.remove(MergedGraphs.named("both").single()))
        assertFalse(own.exists(), "it goes with the merge")
    }

    @Test
    fun `replacing never takes a model that is no merge`() {
        val model = File(dir, "amp/models/onnx/both/model.onnx").apply { parentFile.mkdirs(); writeText("mine") }
        assertEquals("both-2", MergedGraphs.keep(whole("out/both.onnx", "1"), replace = true)!!.name)
        assertEquals("mine", model.readText())
    }

    @Test
    fun `one among the models is renamed and removed`() {
        val kept = MergedGraphs.keep(whole("out/both.onnx", "1"))!!
        val other = MergedGraphs.keep(whole("out/other.onnx", "2"))!!
        assertFailsWith<IllegalArgumentException> { MergedGraphs.rename(kept, "other") }
        for (bad in listOf("", "..", "a/b", ".x")) assertFailsWith<IllegalArgumentException>(bad) { MergedGraphs.rename(kept, bad) }
        val pair = MergedGraphs.rename(kept, "pair")
        assertEquals("pair", pair.name)
        assertEquals(listOf("other", "pair"), MergedGraphs.all().map { it.name })
        assertTrue(MergedGraphs.remove(pair))
        assertEquals(listOf(other), MergedGraphs.all())
        assertTrue(File(dir, "out/both.onnx").isFile, "what it was copied from stays")
    }

    @Test
    fun `one elsewhere is only forgotten`() {
        val out = merged("out/both.onnx", "a")
        MergedGraphs.remember(out)
        assertFalse(MergedGraphs.remove(MergedGraphs.all().single()))
        assertEquals(emptyList(), MergedGraphs.all())
        assertTrue(out.isFile)
    }
}
