package org.example.project.components.terminal.initModel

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
    fun aChatIsWrittenByTheTurnsItsConverterKept() {
        val kept = """"begin":"<s><U>","answer":"<A>","ask":"</s><U>","last":"<A><think></think>","end":"</s>""""
        fun turns(more: String = "") = TextSetup.hub(listOf(folder("tokenizer.json" to "{}", "config.json" to "{}",
            "tokenizer_config.json" to """{"chat_template":"{{ messages }}","chat_turns":{$kept$more}}""")))!!.turns!!
        val chat = listOf("user" to "Hi", "assistant" to "Hello", "user" to "Why?")
        assertEquals("<s><U>Hi<A>Hello</s><U>Why?<A><think></think>", turns().write(chat))
        assertEquals("</s>", turns().end)
        // What the system says has its own place, or goes before the first question
        val told = listOf("system" to "Be brief.") + chat
        assertEquals("<s><S>Be brief.<U>Hi<A>Hello</s><U>Why?<A><think></think>", turns(""","system":["<s><S>","<U>"]""").write(told))
        assertEquals("<s><U>Be brief.\n\nHi<A>Hello</s><U>Why?<A><think></think>", turns().write(told))
        // Two questions in a row are one, and an answer begun is gone on with
        assertEquals("<s><U>Hi\n\nYou?<A><think></think>", turns().write(listOf("user" to "Hi", "user" to "You?")))
        assertEquals("<s><U>Hi<A>Hel", turns().write(listOf("user" to "Hi", "assistant" to "Hel")))
        assertNull(TextSetup.hub(listOf(folder("tokenizer.json" to "{}", "tokenizer_config.json" to """{"chat_turns":{"begin":"<U>"}}""")))!!.turns)
    }

    @Test
    fun aRewriterReadsTheWholeTextAndWritesFromItsStartToken() {
        val dir = folder(
            "tokenizer.json" to """{"version":"1.0","truncation":null,"padding":null,"added_tokens":[
                {"id":0,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":1,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"decoder":null,
                "post_processor":{"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"</s>","type_id":0}}],
                "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],"special_tokens":{"</s>":{"id":"</s>","ids":[1],"tokens":["</s>"]}}},
                "model":{"type":"WordLevel","vocab":{"<pad>":0,"</s>":1,"she":2,"go":3,"went":4},"unk_token":"<pad>"}}""",
            "config.json" to """{"model_type":"t5","eos_token_id":1,"decoder_start_token_id":0}""", "tokenizer_config.json" to "{}",
        )
        val read = ArrayList<List<Long>>()
        val written = ArrayList<Pair<List<Long>, Int>>()
        val decoder = object : org.example.project.components.terminal.window.controller.runtime.Rewriter {
            override val start = 0L
            override val longest = 4
            override val capacity = 8
            override val runtime = "test"
            override val runs = 0
            override fun read(tokens: LongArray) { read += tokens.toList() }
            // "she went went", then the end: a word said twice must not count less
            override fun step(tokens: LongArray, position: Int): FloatArray {
                written += tokens.toList() to position
                return FloatArray(5).also { it[listOf(2, 4, 4, 1)[position]] = 1f; if (position == 2) it[3] = 0.99f }
            }
            override fun reset() {}
            override fun close() {}
        }
        TextModel("t", TextSetup.hub(listOf(dir))!!, decoder).use { model ->
            assertEquals(listOf("she went went"), model.inference("she go"))
            assertEquals(listOf(listOf(2L, 3L, 1L)), read)
            assertEquals(listOf(listOf(0L) to 0, listOf(2L) to 1, listOf(4L) to 2, listOf(4L) to 3), written)
            assertTrue("reads 4 at most" in assertFailsWith<IllegalArgumentException> { model.inference("she go she go") }.message!!)
        }
    }

    @Test
    fun aDecoderIsKnownByItsInputs() {
        assertTrue(TextModel.isDecoder(listOf("input_ids", "attention_mask", "position_ids", "past_key_values.0.key")))
        assertTrue(TextModel.isDecoder(listOf("input_ids", "past_key_values.0.key")))
        assertFalse(TextModel.isDecoder(listOf("input_ids", "attention_mask", "token_type_ids")))
        assertFalse(TextModel.isDecoder(listOf("input_ids", "decoder_input_ids", "position_ids")))
    }

    @Test
    fun aDecoderWithNoPositionsIsToldByItsConfigAndItsWords() {
        val ids = listOf("input_ids", "attention_mask")
        fun gives(vararg shape: Long) = listOf(vektor.TensorSpec("out", shape.toList(), "float32"))
        val writer = listOf(folder("config.json" to """{"architectures":["Gemma3ForCausalLM"],"vocab_size":900}"""))
        assertTrue(TextModel.isDecoder(ids, gives(1, 1, 900), writer))
        assertTrue(TextModel.isDecoder(ids, gives(-1, -1, 900), writer))
        // The same weights made to give vectors, a model that fills in words, and one nothing is known of
        assertFalse(TextModel.isDecoder(ids, gives(1, 128, 64), writer))
        assertFalse(TextModel.isDecoder(ids, gives(1, 900), writer))
        assertFalse(TextModel.isDecoder(ids, gives(1, 128, 900), listOf(folder("config.json" to """{"architectures":["BertForMaskedLM"],"vocab_size":900}"""))))
        assertFalse(TextModel.isDecoder(ids, gives(1, 128, 900), listOf(folder("tokenizer.json" to "{}"))))
        assertFalse(TextModel.isDecoder(ids + "token_type_ids", gives(1, 128, 900), writer))
    }

    @Test
    fun aProgramIsGivenItsTokensAndWhereTheyStand() {
        val given = ArrayList<Pair<List<Long>, List<Long>>>()
        val decoder = org.example.project.components.terminal.initModelOptimized.ProgramDecoder(4096) { (tokens, places) ->
            assertEquals(listOf(1L, tokens.numel) to listOf(tokens.numel), tokens.shape.toList() to places.shape.toList())
            given += tokens.toLongArray().toList() to places.toLongArray().toList()
            listOf(modelrt.runtime.Tensor.of(FloatArray(6) { it.toFloat() }, 1, 2, 3))
        }
        assertEquals(listOf(3f, 4f, 5f), decoder.step(longArrayOf(7, 8), 0).toList(), "the last row")
        decoder.step(longArrayOf(9), 2)
        assertEquals(listOf(listOf(7L, 8L) to listOf(0L, 1L), listOf(9L) to listOf(2L)), given)
        assertEquals(2, decoder.runs)
    }
}
