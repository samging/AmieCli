package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.modules.readModule
import java.io.File
import kotlinx.serialization.json.jsonObject
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Every initModel checks the model once for the files it has: a model that passes is recorded as checked in
 * AMP/models/checks.json and opens at once after; one that fails is closed, recorded as failed and refused, without
 * being opened, until its files change.
 */
class ModelChecksTest {
    private val vektor = ModelFixtures.script()

    private fun target(name: String) = assertNotNull(ModelChecks.targetOf(name))

    @Test
    fun aModelThatPassesIsRecordedAsChecked() {
        ModelFixtures.importedFolder("check-pass", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        assertNull(ModelChecks.currentRecord(target("check-pass")), "not checked before its first initModel")
        vektor.initModel("check-pass").use { m -> assertTrue(m.predict(TEXT) in LABELS) }

        val record = assertNotNull(ModelChecks.currentRecord(target("check-pass")))
        assertEquals(ModelChecks.CHECKED, record.state)
        assertTrue(record.steps.any { it.startsWith("takes input") }, "it was given zeros in its shapes: ${record.steps}")
        assertTrue(record.steps.any { it.contains("in the background") }, "the last step is the background answer: ${record.steps}")
        assertTrue(File(ModelChecks.file().path).readText().contains("check-pass"), "written to AMP/models/${ModelChecks.FILE}")

        // A second initModel opens it at once: the record stays the one of the first check
        vektor.initModel("check-pass").use { }
        assertEquals(record.at, ModelChecks.currentRecord(target("check-pass"))!!.at)
    }

    @Test
    fun aModelThatFailsIsRefusedAndNotOpenedAgain() {
        // NaN weights: it opens and takes its shapes, but answers NaN
        ModelFixtures.importedFolder("check-nan", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        val before = ModelFixtures.held()
        val first = assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-nan") }
        assertTrue(first.reason.contains("NaN"), first.reason)
        val record = assertNotNull(ModelChecks.currentRecord(target("check-nan")))
        assertEquals(ModelChecks.FAILED, record.state)
        assertEquals(first.reason, record.reason)
        assertEquals(before.ortSessions, ModelFixtures.held().ortSessions, "the failed model was closed")

        // Refused from the record: nothing is opened to find out again
        val again = assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-nan") }
        assertTrue(again.message!!.contains("checked before"), again.message)
        assertEquals(before.ortSessions, ModelFixtures.held().ortSessions)
        assertEquals(before.poolSessions, ModelFixtures.held().poolSessions)
    }

    @Test
    fun openModelOpensOnlyWhatIsMarkedAndTestsNothing() {
        val dir = ModelFixtures.importedFolder("check-open", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        assertTrue("never checked" in assertFailsWith<ModelNotCheckedException> { vektor.openModel("check-open") }.message!!)
        assertNull(ModelChecks.recordOf(target("check-open")), "openModel checked nothing")
        vektor.initModel("check-open").use { }
        vektor.openModel("check-open").use { m -> assertTrue(m.predict(TEXT) in LABELS) }
        val file = File(dir, "model.onnx")
        file.writeBytes(ModelFixtures.denseOnnx(nan = true))
        assertTrue("have changed" in assertFailsWith<ModelNotCheckedException> { vektor.openModel("check-open") }.message!!)
        assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-open") }
        assertTrue("it failed its check" in assertFailsWith<ModelNotCheckedException> { vektor.openModel("check-open") }.message!!)
        // The mark is believed: a model that no test would pass opens once it has it, in both
        ModelChecks.optimized(target("check-open"), emptyList())
        vektor.openModel("check-open").use { }
        vektor.initModel("check-open").use { }
        assertFailsWith<IllegalArgumentException> { vektor.openModel("some.jar") }
    }

    @Test
    fun initModelForceOpensWhatFailedAndLeavesTheRecord() {
        ModelFixtures.importedFolder("check-force", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        vektor.initModelForce("check-force").use { m -> assertTrue(m.run(FloatArray(ModelFixtures.IN)).isNotEmpty()) }
        assertNull(ModelChecks.recordOf(target("check-force")), "nothing was checked or marked")
        assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-force") }
        val record = ModelChecks.recordOf(target("check-force"))
        vektor.initModelForce(" check-force ").use { }
        assertEquals(record, ModelChecks.recordOf(target("check-force")))
        assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-force") }
    }

    @Test
    fun aModelWhoseFilesChangedIsCheckedAgain() {
        val dir = ModelFixtures.importedFolder("check-fixed", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        assertFailsWith<ModelCheckFailedException> { vektor.initModel("check-fixed") }
        // A good model put in its place, of the same size: its time tells it apart
        File(dir, "model.onnx").apply { writeBytes(ModelFixtures.denseOnnx()); setLastModified(lastModified() + 2_000) }
        vektor.initModel("check-fixed").use { m -> assertTrue(m.predict(TEXT) in LABELS) }
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(target("check-fixed"))!!.state)
    }

    @Test
    fun forgettingTheRecordChecksItAgain() {
        ModelFixtures.importedFolder("check-forget", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("check-forget").use { }
        val first = ModelChecks.currentRecord(target("check-forget"))!!
        assertTrue(ModelChecks.forget(target("check-forget")))
        assertNull(ModelChecks.recordOf(target("check-forget")))
        Thread.sleep(5)
        vektor.initModel("check-forget").use { }
        assertNotEquals(first.at, ModelChecks.currentRecord(target("check-forget"))!!.at, "checked once more")
    }

    @Test
    fun askingAModelDoesNotMakeItLookChanged() {
        val dir = ModelFixtures.importedFolder("check-logs", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        val stamp = ModelChecks.stampOf(target("check-logs"))
        File(dir, "sessions.log").appendText("asked\n")
        File(dir, ".cache").mkdirs()
        File(dir, ".cache/x").writeText("y")
        assertEquals(stamp, ModelChecks.stampOf(target("check-logs")))
        File(dir, "model.onnx").setLastModified(System.currentTimeMillis() + 5_000)
        assertNotEquals(stamp, ModelChecks.stampOf(target("check-logs")), "a model file that changed does")
    }

    @Test
    fun aModelByPathIsCheckedByItsFile() {
        val file = ModelFixtures.onnxFile("checked-by-path.onnx")
        vektor.initModel(file).use { }
        val t = target(file.path)
        assertEquals(file.canonicalPath, t.key)
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(t)!!.state)
    }

    /** initModel(File("left.onnx")) beside the script: a file name with no folder in front */
    @Test
    fun aBareFileNameIsCheckedAsItsPathIs() {
        val file = File("bare-${System.nanoTime()}.onnx").absoluteFile
        file.writeBytes(ModelFixtures.denseOnnx())
        try {
            assertEquals(ModelChecks.stampOf(target(file.path)), ModelChecks.stampOf(target(file.name)))
            assertEquals(target(file.path).key, target(file.name).key)
        } finally {
            file.delete()
        }
    }

    /** A model file is no intent model: looking for one by its path says nothing, by a name or a path of nothing it does */
    @Test
    fun aModelFileIsNotSaidToBeMissing() {
        fun said(name: String): Boolean {
            val lines = java.util.concurrent.CopyOnWriteArrayList<String>()
            val before = headlessConsole
            headlessConsole = { lines += it.message.orEmpty() }
            try { assertNull(readModule(name)) } finally { headlessConsole = before }
            return lines.any { "no model '$name'" in it }
        }
        val file = ModelFixtures.onnxFile("not-missing.onnx")
        assertFalse(said(file.path))
        assertTrue(said(file.path + ".gone.onnx") && said("no-such-model"))
    }

    @Test
    fun packagesAreNotModelsAndAreNotChecked() {
        assertNull(ModelChecks.targetOf("tool.jar"))
    }

    @Test
    fun openSizesAreFilledAsTheInputsKindNeeds() {
        // As many places as there are tokens
        assertEquals(listOf(1L, 16L) to listOf(16L), ModelChecks.openSizes("input_ids", listOf(1, -1)).toList() to ModelChecks.openSizes("cache_position", listOf(-1)).toList())
        // An image, channels first or last; a mask beside an image; a sound; tokens
        assertEquals(listOf(1L, 3L, 224L, 224L), ModelChecks.openSizes("pixel_values", listOf(-1, 3, -1, -1)).toList())
        assertEquals(listOf(1L, 3L, 224L, 224L), ModelChecks.openSizes("x", listOf(-1, -1, -1, -1)).toList())
        assertEquals(listOf(1L, 224L, 224L, 3L), ModelChecks.openSizes("images", listOf(-1, -1, -1, 3)).toList())
        assertEquals(listOf(1L, 3L, 48L, 224L), ModelChecks.openSizes("x", listOf(-1, 3, 48, -1)).toList())
        assertEquals(listOf(1L, 224L, 224L), ModelChecks.openSizes("pixel_mask", listOf(-1, -1, -1), image = true).toList())
        // What the weights and the configs say goes before the usual sizes: a grayscale model of 28 pixels
        val gray = modelrt.digest.ImageHints(mapOf("x" to modelrt.digest.ImageHints.Channels(1, 1)), null, 28, 28)
        assertEquals(listOf(1L, 1L, 28L, 28L), ModelChecks.openSizes("x", listOf(-1, -1, -1, -1), images = gray).toList())
        assertEquals(listOf(1L, 28L, 28L), ModelChecks.openSizes("pixel_mask", listOf(-1, -1, -1), image = true, images = gray).toList())
        assertEquals(listOf(1L, 16_000L), ModelChecks.openSizes("input_values", listOf(-1, -1)).toList())
        assertEquals(listOf(1L, 16L), ModelChecks.openSizes("input_ids", listOf(-1, -1)).toList())
        assertEquals(listOf(1L, 16L, 80L), ModelChecks.openSizes("feats", listOf(-1, -1, 80)).toList())
        assertEquals(listOf(1L, 256L), ModelChecks.openSizes("style", listOf(1, 256)).toList(), "fixed sizes are kept")
        assertEquals(listOf(1L, 32L, 0L, 96L), ModelChecks.openSizes("past_key_values.0.key", listOf(-1, 32, -1, 96)).toList(), "an empty KV cache")
    }

    @Test
    fun anImageExportThatSaysFeatureExtractorIsAnImage() {
        fun kind(json: String) = org.example.project.components.terminal.window.controller.modelLoaders.imported.Preprocessor(
            kotlinx.serialization.json.Json.parseToJsonElement(json).jsonObject).kind
        val image = org.example.project.components.terminal.window.controller.modelLoaders.imported.Preprocessor.Kind.IMAGE
        val audio = org.example.project.components.terminal.window.controller.modelLoaders.imported.Preprocessor.Kind.AUDIO
        // vit-gpt2-image-captioning's and trocr's, as the Hub has them
        assertEquals(image, kind("""{"feature_extractor_type":"ViTFeatureExtractor","image_mean":[0.5,0.5,0.5],"size":{"height":224,"width":224}}"""))
        assertEquals(image, kind("""{"feature_extractor_type":"DeiTFeatureExtractor","image_processor_type":"DeiTFeatureExtractor","size":{"height":384,"width":384}}"""))
        // whisper's and wav2vec2's
        assertEquals(audio, kind("""{"feature_extractor_type":"WhisperFeatureExtractor","feature_size":80,"chunk_length":30}"""))
        assertEquals(audio, kind("""{"feature_extractor_type":"Wav2Vec2FeatureExtractor","feature_size":1,"sampling_rate":16000}"""))
    }
}
