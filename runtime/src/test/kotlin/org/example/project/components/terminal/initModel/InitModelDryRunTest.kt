package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.modelLoaders.bert.BundledModels
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.modelLoaders.bert.SharedEncoders
import org.example.project.components.terminal.window.controller.modules.ModelPool
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * Dry runs: each model is opened as a script opens it and, as the last step, asked in the background
 * ([InteractionModel.inBackground]) while the caller goes on, and the answer checked. Nothing is trained or written.
 * A model that passes answers on a thread of its own as it does on the script's, which is what a listener, a
 * template or ortAsync asks of it.
 */
class InitModelDryRunTest {
    private val vektor = ModelFixtures.script()

    /** The last step of every dry run: an answer in the background, within [seconds], that is one of [labels] */
    private fun validatesInBackground(m: InteractionModel, text: String = TEXT, labels: List<String> = LABELS, seconds: Long = 30) {
        val job = m.inBackground(text)
        val answers = job.await(seconds * 1000)
        assertNotNull(answers, "no answer in the background within ${seconds}s")
        assertTrue(answers.isNotEmpty(), "the background answer is empty")
        assertTrue(answers.first().substringBeforeLast(':') in labels, "a label it was trained on: $answers")
    }

    @Test
    fun anImportedModel() {
        ModelFixtures.importedFolder("dry-imported", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("dry-imported").use { validatesInBackground(it) }
    }

    @Test
    fun aModelByPath() {
        vektor.initModel(ModelFixtures.onnxFile("dry.onnx")).use { m ->
            val answers = m.inBackground(TEXT).await(30_000)
            assertNotNull(answers)
            assertEquals(ModelFixtures.OUT, answers.size)
        }
    }

    @Test
    fun aQuantizedModel() {
        ModelFixtures.importedFolder("dry-quantized", mapOf("model.onnx" to ModelFixtures.denseOnnx(), "model_int8.onnx" to ModelFixtures.denseOnnx(seed = 5)))
        vektor.initModel("dry-quantized").use { validatesInBackground(it) }
    }

    @Test
    fun aModelAStaticScopeKeeps() {
        ModelFixtures.importedFolder("dry-static", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        val m = OrtScopes.static("dry-static") { vektor.initModel("dry-static") }
        try {
            validatesInBackground(m)
        } finally {
            assertEquals(1, OrtScopes.free("dry-static"))
        }
    }

    /**
     * The whole way, with a real BERT encoder (VEKTOR_MODELS_DIR names a folder with bge/ in it): modelBuilder builds an
     * intent model, which loads the encoder for its embeddings and gives it back, initModel opens it, and it answers in
     * the background. Closed, it leaves no encoder loaded and nothing in the pool.
     */
    @Test
    fun anIntentModelModelBuilderBuilt() {
        assumeTrue("no bge encoder (VEKTOR_MODELS_DIR names a folder with bge/model.onnx); set it to run this", File(BundledModels.encoder, "model.onnx").isFile)
        val rows = listOf(
            "turn the lights on" to "on", "switch the lamp on" to "on", "lights on please" to "on", "put the light on" to "on",
            "turn the lights off" to "off", "switch the lamp off" to "off", "lights off please" to "off", "kill the light" to "off",
            "dim the lights" to "dim", "lower the lamp" to "dim", "make it darker" to "dim", "turn the lights down" to "dim",
        )
        val built = vektor.modelBuilder("dry-intent") { rows }
        assertEquals("dry-intent", built.modelName, "modelBuilder built it")
        assertTrue(SharedEncoders.loaded.isEmpty(), "modelBuilder gave the encoder back once it had the embeddings")
        val m = vektor.initModel("dry-intent")
        validatesInBackground(m, "please turn the lights on", listOf("on", "off", "dim"), seconds = 60)
        m.close()
        assertTrue(SharedEncoders.loaded.isEmpty(), "the encoder was given back when the model closed")
        assertTrue(ModelPool.liveSessions.none { it.label.contains("dry-intent") }, "nothing of it is left in the pool")
    }
}
