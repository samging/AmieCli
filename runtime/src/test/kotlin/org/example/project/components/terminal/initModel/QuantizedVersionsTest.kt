package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.huggingFace.ImportedFile
import org.example.project.components.terminal.window.controller.huggingFace.ImportedList
import org.example.project.components.terminal.window.controller.huggingFace.ImportedSource
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.onnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.QuantizedVersions
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Once a model was quantized, the quantized version is the model: initModel opens it and the old versions go, from the
 * folder and from source.json. A model outside AMP is never changed.
 */
class QuantizedVersionsTest {
    private val vektor = ModelFixtures.script()

    @Test
    fun versionsAreReadFromTheName() {
        assertEquals("model" to null, QuantizedVersions.versionOf(File("model.onnx")))
        assertEquals("model" to "int8", QuantizedVersions.versionOf(File("model_int8.onnx")))
        assertEquals("encoder_model" to "quantized", QuantizedVersions.versionOf(File("encoder_model_quantized.onnx")))
        assertEquals("model" to "fp16", QuantizedVersions.versionOf(File("model_fp16.onnx")))
        assertTrue(QuantizedVersions.rank("quantized") < QuantizedVersions.rank(null), "a quantized version before the full model")
        assertTrue(QuantizedVersions.rank(null) < QuantizedVersions.rank("fp16"), "the full model before another data type")
        assertTrue(QuantizedVersions.rank("int8") < QuantizedVersions.rank("q4"), "8-bit before 4-bit")
    }

    @Test
    fun theQuantizedVersionOpensAndTheOldOnesGo() {
        val dir = ModelFixtures.importedFolder("quant-replace", mapOf(
            "onnx/model.onnx" to ModelFixtures.denseOnnx(seed = 1),
            "onnx/model.onnx_data" to ByteArray(16),
            "onnx/model_fp16.onnx" to ModelFixtures.denseOnnx(seed = 2),
            "onnx/model_quantized.onnx" to ModelFixtures.denseOnnx(seed = 3),
        ))
        ImportedList.write(dir, ImportedSource(repo = "test/quant", revision = "main", format = "onnx", downloadedAt = "2026-12-19T00:00:00Z",
            files = listOf("onnx/model.onnx", "onnx/model.onnx_data", "onnx/model_fp16.onnx", "onnx/model_quantized.onnx", "config.json").map { ImportedFile(it, 1) }))
        File(dir, ImportedList.SOURCE).setWritable(false, false) // sealed, as an import leaves it

        vektor.initModel("quant-replace").use { m ->
            assertEquals("model_quantized", (m as onnxModel).name, "the quantized version is what opens")
            assertEquals(ModelFixtures.OUT, m.inference(TEXT).size)
        }
        assertFalse(File(dir, "onnx/model.onnx").exists(), "the full version is discarded")
        assertFalse(File(dir, "onnx/model.onnx_data").exists(), "with its external data")
        assertFalse(File(dir, "onnx/model_fp16.onnx").exists(), "and the other data type")
        assertTrue(File(dir, "onnx/model_quantized.onnx").exists())
        assertEquals(listOf("onnx/model_quantized.onnx", "config.json"), ImportedList.read(dir)!!.files.map { it.path }, "source.json lists what is there")
        assertFalse(File(dir, ImportedList.SOURCE).canWrite(), "source.json is sealed again")
    }

    @Test
    fun aModelWithNoQuantizedVersionIsLeftAlone() {
        val dir = ModelFixtures.importedFolder("quant-none", mapOf("model.onnx" to ModelFixtures.denseOnnx(), "model_fp16.onnx" to ModelFixtures.denseOnnx(seed = 2)))
        assertTrue(QuantizedVersions.supersede(dir).isEmpty())
        vektor.initModel("quant-none").use { m -> assertEquals("model", (m as onnxModel).name, "the full model before fp16") }
        assertTrue(File(dir, "model_fp16.onnx").exists())
    }

    @Test
    fun aModelOutsideAmpIsOnlyRead() {
        val full = ModelFixtures.onnxFile("outside.onnx")
        val quantized = File(full.parentFile, "outside_quantized.onnx").apply { writeBytes(ModelFixtures.denseOnnx(seed = 3)) }
        vektor.initModel(full).use { m -> assertEquals("outside", (m as onnxModel).name, "a path is opened as given") }
        assertTrue(full.exists() && quantized.exists(), "nothing outside AMP is deleted")
    }

    @Test
    fun theHubDefaultPrefersTheQuantizedVersion() {
        val variants = org.example.project.components.terminal.window.controller.huggingFace.HfListing.VARIANTS
        assertEquals("quantized", variants.first())
        assertTrue(variants.indexOf("int8") < variants.indexOf(null))
        assertNull(variants[QuantizedVersions.QUANTIZED.size])
    }
}
