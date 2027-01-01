package org.example.project.text

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.imported.EncoderDecoderModel
import org.example.project.components.terminal.window.controller.runtime.*
import org.example.project.components.terminal.window.controller.sandbox.*
import org.example.project.components.terminal.window.controller.modelLoaders.bert.*
import vektor.*
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.text.TinyOnnx.Companion.put
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CancellationException
import kotlin.test.*

/** Text generators and encoder-decoder pairs, run by ONNX Runtime on graphs of a few words that say the next word */
class TextGenerationTest {
    private val name = "tiny-${System.nanoTime()}"
    private val dir = Files.createTempDirectory("text").toFile()
    private val sessions = OrtSessions.all.size

    @AfterTest fun clean() {
        ModelSessions.closeAll()
        dir.deleteRecursively()
        TextModels.folder(name).deleteRecursively()
        assertEquals(sessions, OrtSessions.all.size, "a session was left open")
    }

    private fun genai(into: File, cache: Boolean = true) = into.apply {
        put("genai_config.json", """{"model":{"type":"qwen2","eos_token_id":[${TinyOnnx.END}],"decoder":{"filename":"model.onnx"}}}""")
        put("tokenizer.json", TinyOnnx.tokenizer())
        // A template of no known family: the messages as they are
        put("tokenizer_config.json", """{"chat_template":"{{ messages }}"}""")
        put("model.onnx", TinyOnnx.decoder(cache))
    }

    private fun ask(content: String, most: Int = 20, temperature: Double = 0.0) = """{"messages":[{"role":"user","content":"$content"}],"temperature":$temperature,"max_tokens":$most}"""

    @Test
    fun `a generator goes on word by word until its end token, with and without a cache`() {
        for (cache in listOf(true, false)) TextModel("t", genai(File(dir, "$cache"), cache)).use { m ->
            assertEquals(listOf("two three four"), m.inference(ask("start one")))
            assertEquals(listOf("two three"), m.inference(ask("start one", most = 2)))
            assertEquals(listOf("four"), m.inference(ask("one two three", temperature = 0.5)))
            assertEquals("onnxruntime", m.runtime)
            val status = m.getStatus() as Map<*, *>
            assertEquals("qwen2" to 6L, status["family"] to status["tokens answered"])
            assertTrue("threads" !in status && "bounded" !in status, "those are an ExecuTorch program's")
            assertTrue((status["runs"] as Int) > 5)
        }
    }

    @Test
    fun `a long prompt read in chunks gives the same answer`() {
        val before = TextModels.promptChunk
        try {
            TextModel("t", genai(dir)).use { m ->
                val long = "start " + "one two ".repeat(40)
                val whole = m.inference(ask(long))
                TextModels.promptChunk = 7
                assertEquals(whole, m.inference(ask(long)))
                assertEquals(listOf("three four"), whole)
            }
        } finally { TextModels.promptChunk = before }
    }

    @Test
    fun `every chat template known is answered, and a prompt without tokens is refused`() {
        for (mark in listOf("<|start_header_id|>", "<|im_start|>", "<start_of_turn>", "<|user|> <|end|>", "<|user|>", "<|start_of_role|>")) {
            val at = genai(File(dir, "t${mark.hashCode()}")).apply { put("chat_template.jinja", mark) }
            TextModel("t", at).use { assertEquals(1, it.inference(ask("one", most = 3)).size, mark) }
        }
        TextModel("t", genai(dir)).use { assertTrue("no tokens" in assertFailsWith<IllegalArgumentException> { it.inference(ask(" ")) }.message!!) }
    }

    private class Counting(override val capacity: Int?, val said: Int) : Decoder {
        override val runtime = "fake"
        override val details = mapOf("bounded" to true, "threads" to 3)
        override var runs = 0
        var resets = 0
        var closed = false
        override fun step(tokens: LongArray, position: Int) = FloatArray(TinyOnnx.WORDS.size) { if (it == said) 5f else -5f }.also { runs++ }
        override fun reset() { resets++ }
        override fun close() { closed = true }
    }

    @Test
    fun `an answer stops at the program's room, or when its thread is stopped, and leaves the cache empty`() {
        genai(dir)
        val fake = Counting(capacity = 5, said = 3)
        TextModel("t", dir) { fake }.use { m ->
            val status = m.getStatus() as Map<*, *>
            assertEquals(listOf<Any?>("fake", 5, true, 3), listOf("runtime", "tokens kept", "bounded", "threads").map { status[it] }, "what its decoder says of itself too")
            assertEquals(listOf("two two two"), m.inference(ask("one one one")))
            assertTrue("keeps 5 at most" in assertFailsWith<IllegalArgumentException> { m.inference(ask("one one one one one")) }.message!!)
            Thread.currentThread().interrupt()
            assertFailsWith<CancellationException> { m.inference(ask("one")) }
            assertTrue(Thread.interrupted())
            assertEquals(4, fake.resets, "before and after each answer")
        }
        assertTrue(fake.closed)
        // The decoder is given back when the tokenizer can't be opened
        val left = Counting(null, 1)
        dir.put("tokenizer.json", "{ broken")
        assertFails { TextModel("t", dir) { left } }
        assertTrue(left.closed)
    }

    @Test
    fun `a graph a text can't fill is refused with its inputs`() {
        val graph = dir.put("odd.onnx", TinyOnnx().apply {
            input("input_ids", TinyOnnx.INT64, 1, "n"); input("speaker", TinyOnnx.FLOAT, 1, 4)
            node("Identity", listOf("speaker"), "out"); output("out", TinyOnnx.FLOAT, 1, 4)
        }.bytes())
        val session = OrtSessions.open("odd", graph.path)
        try { assertTrue("it takes speaker" in assertFailsWith<IllegalArgumentException> { OrtDecoder("odd", session) }.message!!) }
        finally { session.cancel() }
    }

    @Test
    fun `a Hub export generates through its own inputs, whichever runtime has it`() {
        dir.put("tokenizer.json", TinyOnnx.tokenizer())
        dir.put("config.json", """{"model_type":"tiny","eos_token_id":${TinyOnnx.END}}""")
        for (cache in listOf(true, false)) {
            val file = dir.put("model.onnx", TinyOnnx.decoder(cache))
            openOnnxModel(file.toPath(), listOf(dir)).use { model ->
                assertTrue("generate" in model.abilities)
                assertEquals(listOf("two three four"), model.inference(ask("start one")))
                val other = TextModel.hub("t", model as InteractionModel, listOf(dir))!!
                assertEquals("tensors", other.runtime)
                assertEquals(listOf("three four"), other.inference(ask("one two")))
                other.close()
            }
        }
    }

    @Test
    fun `a text model in AMP is listed, opened by name, and explains an error`() {
        genai(TextModels.folder(name))
        assertTrue(name in TextModels.names())
        val vektor = ModelFixtures.script()
        assertTrue(vektor.hasModel(name))
        vektor.initModel(name).use { assertEquals(listOf("three four"), it.inference(ask("two"))) }
        TextModels.open(name).close()
        try {
            LocalTextModel.open(name)
            assertTrue(LocalTextModel.isOpen(name))
            LocalTextModel.open(name)
            assertTrue(LocalTextModel.answer(name, "one", Question("q", "two", 4, 0.0)).isNotEmpty())
        } finally { LocalTextModel.close() }
        assertFalse(LocalTextModel.isOpen(name))
    }

    private fun pair(): EncoderDecoderModel {
        dir.put("tokenizer.json", TinyOnnx.tokenizer())
        dir.put("config.json", """{"decoder_start_token_id":1,"eos_token_id":[${TinyOnnx.END}],"lang_to_id":{"<|en|>":2,"<|fr|>":3},"task_to_id":{"transcribe":4,"translate":5},
            "no_timestamps_token_id":0,"forced_decoder_ids":[[1,null],[2,4]]}""")
        val encoder = dir.put("encoder_model.onnx", TinyOnnx.encoder())
        val decoder = dir.put("decoder_model.onnx", TinyOnnx.crossDecoder())
        return EncoderDecoderModel("pair", openOnnxModel(encoder.toPath(), listOf(dir)), openOnnxModel(decoder.toPath(), listOf(dir)), null, listOf(dir))
    }

    @Test
    fun `an encoder and decoder pair is wired by hand to an answer`() {
        val m = pair()
        m.use {
            assertEquals(setOf("encoder", "decoder", "tokens", "startToken", "text"), m.abilities)
            val encoded = m.encode("one two")
            assertEquals(listOf(1L, 2L, 2L), encoded.hidden.shape)
            val ids = mutableListOf(m.startToken!!)
            while (ids.last() != m.endToken && ids.size < 20) {
                val logits = m.decoder.run(m.decoderFeeds(encoded, ids.toLongArray())).getValue("logits").floats()
                val row = logits.copyOfRange(logits.size - TinyOnnx.WORDS.size, logits.size)
                ids += row.indices.maxBy { row[it] }.toLong()
            }
            assertEquals("start one two three four end", m.text(ids.toLongArray()))
            assertTrue("Wire them" in assertFailsWith<UnsupportedOperationException> { m.inference("one") }.message!!)
            assertTrue("takes text, not files" in assertFailsWith<IllegalArgumentException> { m.encode(File("x.wav")) }.message!!)
            assertEquals(setOf("encoder", "decoder", "decoderWithPast"), (m.getStatus() as Map<*, *>).keys)
        }
    }

    @Test
    fun `its first tokens name a language and a task, forced, asked for or heard`() {
        pair().use { m ->
            // en is 2, transcribe 4, no timestamps 0
            assertEquals(listOf(1L, 2L, 4L, 0L), m.startTokens(null).toList())
            assertEquals(listOf(1L, 3L, 5L), m.startTokens(null, "<|fr|>", "translate", "timestamps").toList())
            assertEquals(listOf(1L, 2L, 4L, 0L), m.startTokens(m.encode("one"), "notimestamps").toList())
            val said = assertFailsWith<IllegalArgumentException> { m.startTokens(null, "klingon") }.message!!
            assertTrue("a language (en, fr)" in said && "a task (transcribe, translate)" in said, said)
        }
    }

    /** Its tokenizer is native memory with nobody else to give it back */
    @Test
    fun `closing a pair gives its tokenizer back`() {
        val m = pair()
        m.tokens("one")
        val held = EncoderDecoderModel::class.java.getDeclaredField("tokenizerOnce").apply { isAccessible = true }.get(m) as Lazy<*>
        val tokenizer = held.value as ai.djl.huggingface.tokenizers.HuggingFaceTokenizer
        assertFalse(tokenizer.isReleased)
        m.close()
        assertTrue(tokenizer.isReleased, "the tokenizer outlives the model")
    }
}
