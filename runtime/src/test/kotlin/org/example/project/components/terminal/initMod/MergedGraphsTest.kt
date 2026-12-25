package org.example.project.components.terminal.initMod

import java.io.File
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue
import org.example.project.components.terminal.conversion.MergedGraphs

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
            """{"merged":{"file":"$file","how":"parallel","nodes":7,"initModOptim":"executorch","createdAt":"2026-12-25T10:00:00Z"},"models":{${parts.joinToString(",") { "\"$it\":{\"file\":\"/m/$it.onnx\"}" }}}}""",
        )
    }

    @Test
    fun `one put anywhere is remembered with the models in it`() {
        val both = merged("elsewhere/both.onnx", "a", "b")
        assertEquals(emptyList(), MergedGraphs.all(), "not known yet")
        assertTrue(MergedGraphs.remember(both) && MergedGraphs.remember(both))
        val m = MergedGraphs.all().single()
        assertEquals("both" to "parallel", m.name to m.how)
        assertEquals(listOf("a" to "/m/a.onnx", "b" to "/m/b.onnx"), m.parts.map { it.key to it.file.path })
        assertEquals(7 to "executorch", m.nodes to m.runtime)
        assertEquals(both.absoluteFile, MergedGraphs.named("both").single().file)
        both.delete()
        assertEquals(emptyList(), MergedGraphs.all(), "gone with its file")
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
}
