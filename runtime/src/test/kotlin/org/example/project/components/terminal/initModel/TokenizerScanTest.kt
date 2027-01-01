package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import java.io.File
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The byte scan that decides whether a tokenizer.json is read and parsed before it is loaded */
class TokenizerScanTest {
    private fun file(text: String) = File.createTempFile("tokenizer", ".json").apply { deleteOnExit(); writeText(text) }

    @Test
    fun aWordIsFoundWhereverItIsEvenAcrossTheBuffersEdge() {
        val word = "\"Precompiled\""
        assertTrue(ModelText.mentions(file("""{"normalizer":{"type":"Precompiled"}}"""), word))
        // The word starting a few bytes before each 64 KB read ends
        for (back in 1 until word.length) {
            val text = "x".repeat(64 * 1024 - back) + word + "y".repeat(10)
            assertTrue(ModelText.mentions(file(text), word), "split $back bytes before the edge")
        }
        assertTrue(ModelText.mentions(file("z".repeat(200_000) + word), word), "at the very end of a large file")
    }

    @Test
    fun aFileWithoutTheWordIsNotRead() {
        assertFalse(ModelText.mentions(file("""{"normalizer":{"type":"NFC"},"model":{"vocab":{}}}"""), "\"Precompiled\""))
        assertFalse(ModelText.mentions(file("\"Precompile"), "\"Precompiled\""), "a part of the word is not the word")
        assertFalse(ModelText.mentions(file(""), "\"Precompiled\""))
    }
}
