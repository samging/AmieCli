package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import java.io.File
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** What a model that takes token ids says when its repo shipped no tokenizer.json: which repo, and what to put where */
class NoTokenizerTest {
    private fun folder(vararg files: Pair<String, String>) = Files.createTempDirectory("notok").toFile().apply {
        deleteOnExit(); files.forEach { (n, t) -> File(this, n).apply { parentFile.mkdirs(); writeText(t) } }
    }

    @Test
    fun itNamesTheRepoAndTheBaseModelsTokenizer() {
        val dir = folder(
            "source.json" to """{"repo":"segment-any-text/sat-3l-sm","revision":"x","format":"onnx","files":[],"downloadedAt":"now"}""",
            "config.json" to """{"base_model":"xlm-roberta-base","_name_or_path":"../data/models/xlmr"}""",
        )
        val said = ModelText.noTokenizer("sat-3l-sm", listOf(dir))
        assertTrue("its repo segment-any-text/sat-3l-sm ships none" in said, said)
        assertTrue("trained from xlm-roberta-base" in said, said)
        assertTrue("https://huggingface.co/xlm-roberta-base/resolve/main/tokenizer.json" in said, said)
        assertTrue("in $dir" in said, said)
    }

    @Test
    fun aLocalTrainingPathIsNoBaseModel() {
        val said = ModelText.noTokenizer("m", listOf(folder("config.json" to """{"_name_or_path":"../data/models/xlmr"}""")))
        assertFalse("../data" in said, said)
        assertTrue("the model it was trained from" in said, said)
    }

    @Test
    fun aPlainModelOnnxIsNamedByItsFolder() {
        assertEquals("sat-3l-sm", ModelText.shownName(File("/amp/models/onnx/sat-3l-sm/model.onnx")))
        assertEquals("minilm", ModelText.shownName(File("/amp/models/onnx/minilm/onnx/model_q4.onnx")))
        assertEquals("encoder_model", ModelText.shownName(File("/amp/models/onnx/t5/onnx/encoder_model.onnx")))
    }
}
