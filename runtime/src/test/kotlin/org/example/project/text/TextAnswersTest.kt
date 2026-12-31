package org.example.project.text

import org.example.project.components.terminal.window.controller.modelLoaders.bert.*
import vektor.*
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import org.example.project.text.TinyOnnx.Companion.put
import java.io.File
import java.nio.file.Files
import kotlin.math.exp
import kotlin.test.*

/**
 * What a text model from the Hub answers: a label, a label a word, a masked word, a span, a vector. The graphs give the
 * numbers written into them, so the answer a Python pipeline would give is known. Most were wrong before the run of
 * 217 text models (model-tests/text/README.md)
 */
class TextAnswersTest {
    private val dir = Files.createTempDirectory("answers").toFile()
    private val sessions = OrtSessions.all.size

    @AfterTest fun clean() {
        dir.deleteRecursively()
        assertEquals(sessions, OrtSessions.all.size, "a session was left open")
    }

    private val v = TinyOnnx.WORDS.size.toLong()
    private fun sigmoid(x: Float) = 1 / (1 + exp(-x))

    /** A model that looks each word up in [table] ([width] numbers a word), whatever [output] is called */
    private fun words(table: FloatArray, width: Int, output: String = "logits") = TinyOnnx().apply {
        input("input_ids", TinyOnnx.INT64, "batch", "seq")
        input("attention_mask", TinyOnnx.INT64, "batch", "seq")
        floats("table", table, v, width.toLong())
        node("Gather", listOf("table", "input_ids"), output)
        output(output, TinyOnnx.FLOAT, "batch", "seq", width)
    }.bytes()

    /** A classifier that gives [logits] for a text of one word */
    private fun classes(vararg logits: Float) = TinyOnnx().apply {
        input("input_ids", TinyOnnx.INT64, "batch", "seq")
        floats("table", FloatArray(TinyOnnx.WORDS.size * logits.size) { logits[it % logits.size] }, v, logits.size.toLong())
        longs("first", 0)
        node("Gather", listOf("input_ids", "first"), "one", "axis" to 1L)
        longs("flat", -1)
        node("Reshape", listOf("one", "flat"), "row")
        node("Gather", listOf("table", "row"), "logits")
        output("logits", TinyOnnx.FLOAT, "batch", logits.size)
    }.bytes()

    private fun open(model: ByteArray, config: String, tokenizer: String = TinyOnnx.tokenizer()) =
        File(dir, "m").apply { put("model.onnx", model); put("tokenizer.json", tokenizer); put("config.json", config) }.let { openOnnxModel(it.resolve("model.onnx").toPath(), listOf(it)) }

    private fun scores(answer: List<String>) = answer.associate { it.substringBeforeLast(':') to it.substringAfterLast(':').toFloat() }

    @Test
    fun `a text's label comes with its probability, the likeliest first`() {
        open(classes(1f, 3f), """{"id2label":{"0":"bad","1":"good"}}""").use { m ->
            val said = m.inference("one two")
            assertEquals("good", said.first().substringBefore(':'))
            assertEquals(0.881f, scores(said).getValue("good"), 0.001f)
            assertEquals(1f, scores(said).values.sum(), 0.001f)
        }
    }

    @Test
    fun `each word gets its label`() {
        val table = FloatArray(TinyOnnx.WORDS.size * 2) { if (it / 2 >= 4 == (it % 2 == 1)) 1f else 0f }
        open(words(table, 2), """{"id2label":{"0":"LOW","1":"HIGH"}}""").use { m ->
            assertEquals(listOf("one:LOW", "two:LOW", "three:HIGH", "four:HIGH"), m.inference("one two three four"))
        }
    }

    /** Text into vectors by hand, as clustering takes them: texts of different lengths, padded into one run */
    @Test
    fun `padded texts run together give the numbers they give alone`() {
        open(TinyOnnx.encoder(width = 7), "{}").use { m ->
            val texts = listOf(longArrayOf(2, 3, 4), longArrayOf(5))
            fun feeds(rows: List<LongArray>) = rows.maxOf { it.size }.let { n ->
                val shape = longArrayOf(rows.size.toLong(), n.toLong())
                mapOf<String, Any>("input_ids" to tensorOf(rows.flatMap { it.copyOf(n).toList() }.toLongArray(), *shape),
                    "attention_mask" to tensorOf(rows.flatMap { r -> LongArray(n) { if (it < r.size) 1 else 0 }.toList() }.toLongArray(), *shape))
            }
            val together = m.run(feeds(texts)).getValue("last_hidden_state")
            assertEquals(listOf(2L, 3L, 7L), together.shape.toList())
            texts.forEachIndexed { i, ids ->
                val alone = m.run(feeds(listOf(ids))).getValue("last_hidden_state").floats()
                assertContentEquals(alone, together.floats().copyOfRange(i * 21, i * 21 + alone.size))
            }
        }
    }

    /** `one [MASK]`: at [MASK] (word 0) the model says "three", at any other word "end" */
    private fun masked(mask: String, lstrip: Boolean): List<String> {
        val table = FloatArray(TinyOnnx.WORDS.size * TinyOnnx.WORDS.size) { val word = it / TinyOnnx.WORDS.size; if (it % TinyOnnx.WORDS.size == (if (word == 0) 4 else 6)) 9f else 0f }
        val tokenizer = TinyOnnx.tokenizer().replace("\"unk\":0", "\"$mask\":0").replace("\"unk_token\":\"unk\"", "\"unk_token\":\"$mask\"")
            .replace("\"added_tokens\":[]", """"added_tokens":[{"id":0,"content":"$mask","single_word":false,"lstrip":$lstrip,"rstrip":false,"normalized":false,"special":true}]""")
        return open(words(table, TinyOnnx.WORDS.size), """{"vocab_size":7,"architectures":["BertForMaskedLM"]}""", tokenizer).use { it.inference("one $mask two") }
    }

    @Test
    fun `a masked word is read at the mask`() = assertEquals("three", masked("[MASK]", lstrip = false).first().substringBefore(':'))

    /** RoBERTa, ALBERT and ModernBERT take the space before the mask into its token: ' <mask>' */
    @Test
    fun `a mask that takes the space before it is found too`() = assertEquals("three", masked("<mask>", lstrip = true).first().substringBefore(':'))

    @Test
    fun `a reranker's single number is its own score, not always 1`() {
        open(classes(-2f), """{"id2label":{"0":"LABEL_0"}}""").use { m -> assertEquals(sigmoid(-2f), scores(m.inference("one")).getValue("LABEL_0"), 0.001f) }
    }

    @Test
    fun `labels that can hold together are each scored alone`() {
        open(classes(2f, 3f, -4f), """{"problem_type":"multi_label_classification","id2label":{"0":"rude","1":"toxic","2":"threat"}}""").use { m ->
            val said = scores(m.inference("one"))
            assertEquals(sigmoid(2f), said.getValue("rude"), 0.001f)
            assertEquals(sigmoid(-4f), said.getValue("threat"), 0.001f)
        }
    }

    // answer(text, tokens, embed)

    private val dirOf get() = File(dir, "m")
    private fun cos(a: FloatArray, b: FloatArray) = a.indices.sumOf { (a[it] * b[it]).toDouble() }

    @Test
    fun `answer gives a text's vector to embed, and without it says how long it is`() {
        open(TinyOnnx.encoder(width = 7), "{}").use { m ->
            assertTrue(m.answer("one two")!!.startsWith("vector of 7 numbers"))
            val vectors = mutableListOf<FloatArray>()
            assertEquals("vector of 7 numbers", m.answer("one two") { v -> vectors += v })
            m.answer("one two one two", embed = { vectors += it })
            m.answer("four", embed = { vectors += it })
            // The mean of the words 2 and 3, of length 1
            assertEquals(listOf(0f, 0f, 0.7071f, 0.7071f, 0f, 0f, 0f), vectors[0].map { Math.round(it * 10_000) / 10_000f })
            assertEquals(1.0, cos(vectors[0], vectors[1]), 1e-5)
            assertEquals(0.0, cos(vectors[0], vectors[2]), 1e-5)
            assertFailsWith<IllegalArgumentException> { m.answer(" ", embed = { fail("a vector of nothing") }) }
            // The caller's code runs outside the model's lock
            m.answer("one", embed = { m.close() })
        }
    }

    @Test
    fun `words are pooled as the repo says`() {
        dirOf.put("1_Pooling/config.json", """{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}""")
        dirOf.put("modules.json", """[{"type":"sentence_transformers.models.Transformer"}]""")
        open(words(FloatArray(TinyOnnx.WORDS.size * 2) { it.toFloat() }, 2, "last_hidden_state"), "{}").use { m ->
            m.answer("two three") { assertContentEquals(floatArrayOf(6f, 7f), it) }
        }
    }

    @Test
    fun `an embedding model with labels in its config is no tagger, and a classifier gives no vector`() {
        open(TinyOnnx.encoder(width = 7), """{"id2label":{"0":"LABEL_0","1":"LABEL_1"}}""").use { m ->
            assertTrue(m.inference("one two").single().startsWith("vector of 7 numbers"))
            m.answer("one") { assertEquals(7, it.size) }
        }
        open(classes(1f, 3f), """{"id2label":{"0":"bad","1":"good"}}""").use { m ->
            assertTrue("no vector" in assertFailsWith<IllegalArgumentException> { m.answer("one") { fail("no vector") } }.message!!)
            assertEquals("good", m.answer("one", embed = null)!!.substringBefore(':'))
        }
    }

    @Test
    fun `a model without a tokenizer opens, and takes the ids tokens gives`() {
        open(TinyOnnx.encoder(width = 7), "{}")
            .close()
        File(dirOf, "tokenizer.json").delete()
        openOnnxModel(dirOf.resolve("model.onnx").toPath(), listOf(dirOf)).use { m ->
            assertNull(ModelChecks.probe(m, mutableListOf()))
            val said = assertFailsWith<IllegalArgumentException> { m.answer("one") }.message!!
            assertTrue("tokenizer.json" in said && "tokens = {" in said, said)
            m.answer("one two", tokens = { longArrayOf(2, 3) }, embed = { assertEquals(0.7071f, it[3], 1e-3f) })
            assertTrue(m.answer("one two", tokens = { longArrayOf(2, 3) })!!.startsWith("vector of 7"))
        }
    }

    @Test
    fun `tokens is not asked when the model has its own, and the tokenizer is not opened for tensors`() {
        open(TinyOnnx.encoder(width = 7), "{}").use { m -> assertNotNull(m.answer("one", tokens = { fail("it has a tokenizer") })) }
        // A broken tokenizer is only met by a text
        open(TinyOnnx.encoder(width = 7), "{}", tokenizer = "{ broken").use { m ->
            val ids = tensorOf(longArrayOf(2, 3), 1, 2)
            assertEquals(listOf(1L, 2L, 7L), m.run(mapOf("input_ids" to ids, "attention_mask" to ids)).getValue("last_hidden_state").shape)
            assertFails { m.answer("one") }
        }
    }

    @Test
    fun `a text without words is answered with nothing`() = open(classes(1f, 3f), "{}").use { m ->
        assertEquals(emptyList(), m.inference(" "))
        assertNull(m.answer(""))
    }

    // A text without the model's mask

    /** A model that says "three" at its mask, [sure]ly or not */
    private fun filler(sure: Boolean) = TinyOnnx.tokenizer().replace("\"unk\":0", "\"<mask>\":0").replace("\"unk_token\":\"unk\"", "\"unk_token\":\"four\"")
        .replace("\"added_tokens\":[]", """"added_tokens":[{"id":0,"content":"<mask>","single_word":false,"lstrip":true,"rstrip":false,"normalized":false,"special":true}]""")
        .let { t -> open(words(FloatArray(TinyOnnx.WORDS.size * TinyOnnx.WORDS.size) { if (it == 4) (if (sure) 9f else 0.1f) else 0f }, TinyOnnx.WORDS.size), """{"vocab_size":7,"architectures":["RobertaForMaskedLM"]}""", t) }

    @Test
    fun `another model's mask or a blank is read as this one's, and a sure guess is taken`() {
        filler(sure = true).use { m ->
            assertTrue(m.can("fill"))
            for (text in listOf("one [MASK] two", "one ___ two", "one <|mask|>", "one two.")) assertEquals("three", m.answer(text)!!.substringBefore(':'), text)
            assertNull(ModelChecks.probe(m, mutableListOf()))
        }
    }

    @Test
    fun `without a mask or a sure guess it asks for the mask by its name`() {
        filler(sure = false).use { m ->
            assertEquals("three", m.answer("one <mask>")!!.substringBefore(':'))
            assertTrue("put <mask> where it is missing" in assertFailsWith<IllegalArgumentException> { m.answer("one two") }.message!!)
            assertNull(ModelChecks.probe(m, mutableListOf()))
        }
    }

    /** jina-clip-v1's text half: a text of padding alone is NaN, any real one is fine */
    @Test
    fun `a model that is NaN on padding alone still passes its check`() {
        val table = FloatArray(TinyOnnx.WORDS.size * 2) { if (it < 2) Float.NaN else 1f }
        open(words(table, 2, "text_embeds"), "{}").use { m -> assertNull(ModelChecks.probe(m, mutableListOf())) }
    }

    private fun labelled(count: Int, most: Int) = open(words(FloatArray(TinyOnnx.WORDS.size * 2), 2), """{"max_position_embeddings":$most,"id2label":{"0":"A","1":"B"}}""")
        .use { m -> m.inference("one ".repeat(count).trim()).size }

    /** ariadne-1.0 takes 384 tokens and fails on more */
    @Test
    fun `a text longer than the model takes is cut to what it takes`() = assertEquals(20, labelled(30, most = 20))

    /** ModernBERT takes 8192 */
    @Test
    fun `a text the model takes whole is not cut`() = assertEquals(600, labelled(600, most = 8192))

    /** A GPT-2 of 512 places: writing on from a text that fills them all ran past its last place */
    @Test
    fun `writing on stops at the tokens the model takes`() {
        val table = FloatArray(TinyOnnx.WORDS.size * TinyOnnx.WORDS.size) { if (it % TinyOnnx.WORDS.size == 3) 9f else 0f }
        open(words(table, TinyOnnx.WORDS.size), """{"vocab_size":7,"n_positions":5,"architectures":["GPT2LMHeadModel"]}""").use { m ->
            assertEquals(listOf("two", "two", "two"), m.inference("one one one").first().trim().split(" "))
            assertEquals("two", m.inference("one ".repeat(9).trim()).first().trim())
        }
    }

    /** A reader of texts: an answer starts at "two" and ends at "three", whatever stands around them */
    private fun reader(config: String = "{}") = TinyOnnx().apply {
        input("input_ids", TinyOnnx.INT64, "batch", "seq")
        for ((side, word) in listOf("start" to "two", "end" to "three")) {
            floats("$side table", FloatArray(TinyOnnx.WORDS.size) { if (TinyOnnx.WORDS[it] == word) 12f else 0f }, v)
            node("Gather", listOf("$side table", "input_ids"), "${side}_logits")
            output("${side}_logits", TinyOnnx.FLOAT, "batch", "seq")
        }
    }.bytes().let { open(it, config) }

    @Test
    fun `a question is answered with the words of the text`() = reader().use { m ->
        assertTrue(m.can("find"))
        val said = m.answer("one four", about = "one two  three four")!!
        assertEquals("two  three", said.substringBeforeLast(':'), "as the text has it, both spaces too")
        assertTrue(said.substringAfterLast(':').toFloat() > 0.9f, said)
        // In one text: the question, then on the next line or after its question mark what it is about
        assertEquals("two  three", m.predict("one four\none two  three four"))
        assertEquals("two three", m.predict("one four? one two three"))
        assertEquals("two three", m.scores("one four?\n\nfour two three").keys.first())
        assertNull(ModelChecks.probe(m, mutableListOf()), "its opening check asks it a question")
    }

    @Test
    fun `an answer in the question is no answer, and what stands before it in code points counts right`() = reader().use { m ->
        assertEquals("two three", m.answer("two three one", about = "👋🏽 é one two three")!!.substringBeforeLast(':'))
        assertTrue(m.answer("two three", about = "one four one")!!.substringAfterLast(':').toFloat() < 0.5f, "the text doesn't say")
    }

    @Test
    fun `a text longer than the model takes is read in parts`() = reader("""{"max_position_embeddings":20}""").use { m ->
        for (before in listOf(0, 10, 17, 18, 19, 35, 90))
            assertEquals("two three", m.answer("one four", about = "one ".repeat(before) + "two three" + " four".repeat(40))!!.substringBeforeLast(':'), "$before words before it")
        assertContains(assertFailsWith<IllegalArgumentException> { m.answer("one ".repeat(30), about = "two three") }.message!!, "ask a shorter one")
    }

    @Test
    fun `a question alone asks for the text, and nothing is answered with nothing`() = reader().use { m ->
        assertContains(assertFailsWith<IllegalArgumentException> { m.inference("one two three") }.message!!, "about = ")
        assertEquals(emptyList(), m.inference(""))
        assertNull(m.answer("one", about = " "))
    }

    @Test
    fun `two texts are scored together, and a model of one text refuses the second`() {
        open(classes(2f), "{}").use { m -> assertEquals(sigmoid(2f), m.answer("one", about = "two")!!.substringAfter(':').toFloat(), 1e-4f) }
        open(words(FloatArray(TinyOnnx.WORDS.size * 2), 2), """{"id2label":{"0":"A","1":"B"}}""").use { m ->
            assertFailsWith<UnsupportedOperationException> { m.answer("one", about = "two") }
            assertFailsWith<UnsupportedOperationException> { m.answer("one", about = "two") { } }
        }
    }

    /** granite-embedding-30m-english calls its hidden states logits: each word was given a label of 384 */
    @Test
    fun `hidden states an export calls logits are a vector, not a label a word`() =
        open(words(FloatArray(TinyOnnx.WORDS.size * 384) { (it % 384 + 1f) }, 384), "{}").use { m ->
            assertContains(m.inference("one two").single(), "vector of 384 numbers")
            var size = 0
            m.answer("one two") { size = it.size }
            assertEquals(384, size)
        }
}
