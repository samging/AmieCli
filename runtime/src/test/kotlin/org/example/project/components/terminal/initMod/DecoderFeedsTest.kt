package org.example.project.components.terminal.initMod

import ai.onnxruntime.OnnxJavaType
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.runtime.TextSetup
import java.io.File
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * What a decoder-only export needs around its generation loop: feeds in the type its graph declares (float16 and
 * bfloat16 from floats), the old tokenizer.json forms a newer tokenizers writes rewritten, and its end tokens and chat
 * template read from the repo's own files
 */
class DecoderFeedsTest {
    private fun folder(vararg files: Pair<String, String>) = Files.createTempDirectory("decoder").toFile().apply {
        deleteOnExit(); files.forEach { (n, t) -> File(this, n).apply { parentFile.mkdirs(); writeText(t) } }
    }

    @Test
    fun floatsBecomeTheDeclaredHalfTypes() {
        OrtFeeds.tensor(floatArrayOf(1f, -2.5f, 0f), longArrayOf(1, 3), OnnxJavaType.FLOAT16).use { t ->
            assertEquals(OnnxJavaType.FLOAT16, t.info.type)
            // ONNX Runtime reads float16 back as floats
            assertContentEquals(floatArrayOf(1f, -2.5f, 0f), FloatArray(3).also { t.floatBuffer.get(it) })
        }
        OrtFeeds.tensor(floatArrayOf(1f, 3f), longArrayOf(2), OnnxJavaType.BFLOAT16).use { t ->
            assertEquals(OnnxJavaType.BFLOAT16, t.info.type)
            assertContentEquals(floatArrayOf(1f, 3f), FloatArray(2).also { t.floatBuffer.get(it) })
        }
    }

    @Test
    fun bfloat16RoundsToNearest() {
        assertEquals(0x3F80.toShort(), OrtFeeds.bfloat16(1f))
        // 1 + 2^-8 is half way between two bfloat16s: to the even one, 1
        assertEquals(0x3F80.toShort(), OrtFeeds.bfloat16(1f + 1f / 256))
        assertEquals(0x3F81.toShort(), OrtFeeds.bfloat16(1f + 3f / 512))
    }

    @Test
    fun idsTakeTheDeclaredIntegerTypeAndFloatsAreNotCut() {
        OrtFeeds.tensor(longArrayOf(5, 6), longArrayOf(1, 2), OnnxJavaType.INT32).use { assertEquals(OnnxJavaType.INT32, it.info.type) }
        OrtFeeds.tensor(booleanArrayOf(true), longArrayOf(1), OnnxJavaType.BOOL).use { assertEquals(OnnxJavaType.BOOL, it.info.type) }
        assertFailsWith<IllegalArgumentException> { OrtFeeds.tensor(floatArrayOf(1.5f), longArrayOf(1), OnnxJavaType.INT64) }
    }

    @Test
    fun anEmptyCacheHasTheDeclaredType() {
        OrtFeeds.empty(longArrayOf(1, 2, 0, 64), OnnxJavaType.FLOAT16).use { t ->
            assertEquals(OnnxJavaType.FLOAT16, t.info.type)
            assertContentEquals(longArrayOf(1, 2, 0, 64), t.info.shape)
        }
    }

    @Test
    fun aNewerTokenizerFileIsRewrittenToOldForms() {
        // Kokoro's: a model without its type, a template without pairs, and Supertonic's FixedLength pre-tokenizer
        val json = kotlinx.serialization.json.Json.parseToJsonElement(
            """{"version":"1.0","added_tokens":[],"normalizer":null,
               "pre_tokenizer":{"type":"FixedLength","length":1},
               "post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"$","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"$","type_id":0}}],
                 "special_tokens":{"$":{"id":"$","ids":[0],"tokens":["$"]}}},
               "decoder":null,"model":{"vocab":{"$":0,"a":1,"b":2}}}""",
        ) as kotlinx.serialization.json.JsonObject
        val (rewritten, changes) = ModelText.compatible(json)!!
        assertEquals(4, changes.size, changes.toString())
        val file = File(folder(), "tokenizer.json").apply { writeText(json.toString()) }
        val tokenizer = ModelText.openTokenizer(file)
        tokenizer.use { assertContentEquals(longArrayOf(0, 1, 2, 0), it.encode("ab").ids) }
        assertTrue("WordLevel" in rewritten.toString())
    }

    @Test
    fun mergesOfTokensOutsideTheVocabularyAreDropped() {
        val json = kotlinx.serialization.json.Json.parseToJsonElement(
            """{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b","a x"]}}""",
        ) as kotlinx.serialization.json.JsonObject
        val (rewritten, changes) = ModelText.compatible(json)!!
        assertEquals(listOf("1 merges of tokens outside its vocabulary dropped"), changes)
        assertFalse("a x" in rewritten.toString())
    }

    @Test
    fun aFileTheTokenizerReadsIsLeftAlone() {
        assertNull(ModelText.compatible(kotlinx.serialization.json.Json.parseToJsonElement(
            """{"model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}""") as kotlinx.serialization.json.JsonObject))
    }

    @Test
    fun aHubExportSaysItsEndTokensAndTemplate() {
        val dir = folder(
            "tokenizer.json" to "{}",
            "config.json" to """{"model_type":"qwen3","eos_token_id":151645}""",
            "generation_config.json" to """{"eos_token_id":[151645,151643]}""",
            "tokenizer_config.json" to """{"chat_template":"{% for m in messages %}<|im_start|>{{ m.role }}{% endfor %}"}""",
        )
        val setup = TextSetup.hub(listOf(dir))!!
        assertEquals("qwen3", setup.family)
        assertEquals(setOf(151645L, 151643L), setup.stops)
        assertTrue("<|im_start|>" in setup.template)
        assertFalse(setup.guessChat)
        assertNull(TextSetup.hub(listOf(folder("config.json" to "{}"))))
    }

    @Test
    fun aDecoderIsKnownByItsInputs() {
        assertTrue(TextModel.isDecoder(listOf("input_ids", "attention_mask", "position_ids", "past_key_values.0.key")))
        assertTrue(TextModel.isDecoder(listOf("input_ids", "past_key_values.0.key")))
        assertFalse(TextModel.isDecoder(listOf("input_ids", "attention_mask", "token_type_ids")))
        assertFalse(TextModel.isDecoder(listOf("input_ids", "decoder_input_ids", "position_ids")))
    }
}
