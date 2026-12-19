package org.example.project.components.terminal.initMod

import org.example.project.components.terminal.initMod.ModelFixtures.LABELS
import org.example.project.components.terminal.initMod.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Every initMod checks the model once for the files it has: a model that passes is recorded as checked in
 * AMP/models/checks.json and opens at once after; one that fails is closed, recorded as failed and refused, without
 * being opened, until its files change.
 */
class ModelChecksTest {
    private val amie = ModelFixtures.script()

    private fun target(name: String) = assertNotNull(ModelChecks.targetOf(name))

    @Test
    fun aModelThatPassesIsRecordedAsChecked() {
        ModelFixtures.importedFolder("check-pass", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        assertNull(ModelChecks.currentRecord(target("check-pass")), "not checked before its first initMod")
        amie.initMod("check-pass").use { m -> assertTrue(m.predict(TEXT) in LABELS) }

        val record = assertNotNull(ModelChecks.currentRecord(target("check-pass")))
        assertEquals(ModelChecks.CHECKED, record.state)
        assertTrue(record.steps.any { it.startsWith("takes input") }, "it was given zeros in its shapes: ${record.steps}")
        assertTrue(record.steps.any { it.contains("in the background") }, "the last step is the background answer: ${record.steps}")
        assertTrue(File(ModelChecks.file().path).readText().contains("check-pass"), "written to AMP/models/${ModelChecks.FILE}")

        // A second initMod opens it at once: the record stays the one of the first check
        amie.initMod("check-pass").use { }
        assertEquals(record.at, ModelChecks.currentRecord(target("check-pass"))!!.at)
    }

    @Test
    fun aModelThatFailsIsRefusedAndNotOpenedAgain() {
        // NaN weights: it opens and takes its shapes, but answers NaN
        ModelFixtures.importedFolder("check-nan", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        val before = ModelFixtures.held()
        val first = assertFailsWith<ModelCheckFailedException> { amie.initMod("check-nan") }
        assertTrue(first.reason.contains("NaN"), first.reason)
        val record = assertNotNull(ModelChecks.currentRecord(target("check-nan")))
        assertEquals(ModelChecks.FAILED, record.state)
        assertEquals(first.reason, record.reason)
        assertEquals(before.ortSessions, ModelFixtures.held().ortSessions, "the failed model was closed")

        // Refused from the record: nothing is opened to find out again
        val again = assertFailsWith<ModelCheckFailedException> { amie.initMod("check-nan") }
        assertTrue(again.message!!.contains("checked before"), again.message)
        assertEquals(before.ortSessions, ModelFixtures.held().ortSessions)
        assertEquals(before.poolSessions, ModelFixtures.held().poolSessions)
    }

    @Test
    fun aModelWhoseFilesChangedIsCheckedAgain() {
        val dir = ModelFixtures.importedFolder("check-fixed", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        assertFailsWith<ModelCheckFailedException> { amie.initMod("check-fixed") }
        // A good model put in its place, of the same size: its time tells it apart
        File(dir, "model.onnx").apply { writeBytes(ModelFixtures.denseOnnx()); setLastModified(lastModified() + 2_000) }
        amie.initMod("check-fixed").use { m -> assertTrue(m.predict(TEXT) in LABELS) }
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(target("check-fixed"))!!.state)
    }

    @Test
    fun forgettingTheRecordChecksItAgain() {
        ModelFixtures.importedFolder("check-forget", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        amie.initMod("check-forget").use { }
        val first = ModelChecks.currentRecord(target("check-forget"))!!
        assertTrue(ModelChecks.forget(target("check-forget")))
        assertNull(ModelChecks.recordOf(target("check-forget")))
        Thread.sleep(5)
        amie.initMod("check-forget").use { }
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
        amie.initMod(file.path).use { }
        val t = target(file.path)
        assertEquals(file.canonicalPath, t.key)
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(t)!!.state)
    }

    @Test
    fun packagesAreNotModelsAndAreNotChecked() {
        assertNull(ModelChecks.targetOf("tool.jar"))
    }
}
