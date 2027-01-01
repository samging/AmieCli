package org.example.project.text

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtException
import ai.onnxruntime.OrtSession
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.OnnxLastScores
import org.example.project.components.terminal.window.controller.modelLoaders.OrtBinding
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.runtime.Decoder
import org.example.project.components.terminal.window.controller.runtime.OrtDecoder
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.text.TinyOnnx.Companion.put
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CancellationException
import java.util.concurrent.Executors
import kotlin.random.Random
import kotlin.test.*

/** A text model on the GPU: what it read stays there from word to word, and the last token's scores alone are made */
class GpuTextTest {
    private val dir = Files.createTempDirectory("gpu-text").toFile()
    private val sessions = OrtSessions.all.size

    @AfterTest fun clean() {
        dir.deleteRecursively()
        assertEquals(sessions, OrtSessions.all.size, "a session was left open")
    }

    /** As [TinyOnnx.decoder], its scores made by a layer of their own over what it thinks of each token, as a real one's are */
    private fun decoder(): ByteArray {
        val v = TinyOnnx.WORDS.size
        return TinyOnnx().apply {
            input("input_ids", TinyOnnx.INT64, "batch", "seq")
            input("attention_mask", TinyOnnx.INT64, "batch", "total")
            input("past_key_values.0.key", TinyOnnx.FLOAT, "batch", 1, "past", 1)
            floats("words", FloatArray(v * v) { if (it % v == it / v) 1f else 0f }, v.toLong(), v.toLong())
            floats("next", FloatArray(v * v) { if (it % v == it / v + 1) 20f else 0f }, v.toLong(), v.toLong())
            floats("half", floatArrayOf(0.5f), 1)
            node("Gather", listOf("words", "input_ids"), "thought")
            node("MatMul", listOf("thought", "next"), "raw")
            node("Mul", listOf("raw", "half"), "logits")
            longs("axes", 1, 3)
            node("Cast", listOf("input_ids"), "read", "to" to TinyOnnx.FLOAT)
            node("Unsqueeze", listOf("read", "axes"), "wide")
            node("Concat", listOf("past_key_values.0.key", "wide"), "present.0.key", "axis" to 2L)
            output("logits", TinyOnnx.FLOAT, "batch", "seq", v)
            output("present.0.key", TinyOnnx.FLOAT, "batch", 1, "total", 1)
        }.bytes()
    }

    private fun ids(vararg words: Long) = OrtFeeds.tensor(words, longArrayOf(1, words.size.toLong()), null)
    private fun ones(count: Int) = OrtFeeds.tensor(LongArray(count) { 1 }, longArrayOf(1, count.toLong()), null)

    private fun <T> onGpu(block: () -> T): T = Engine.with(Engine(gpu = true), block)

    // A build machine may have no GPU: what needs one is skipped there, unless VEKTOR_TEST_GPU=required says it has one
    private fun session(graph: ByteArray, name: String = "gpu-text"): ManagedSession {
        val file = dir.put("$name.onnx", graph)
        val opened = runCatching { OrtSessions.open(name, file.path, gpu = true) }
        opened.exceptionOrNull()?.let { if (System.getenv("VEKTOR_TEST_GPU") == "required") throw it; assumeTrue("no GPU here: ${it.message}", "can't be opened on the GPU" !in it.message.orEmpty()); throw it }
        return opened.getOrThrow()
    }

    private fun write(model: Decoder, prompt: LongArray, words: Int): List<Long> {
        var seen = 0
        prompt.dropLast(1).chunked(3).forEach { model.skim(it.toLongArray(), seen); seen += it.size }
        var next = prompt.last()
        return List(words) { model.step(longArrayOf(next), seen++).let { row -> assertEquals(TinyOnnx.WORDS.size, row.size); TextModel.best(row, 1).single().toLong() }.also { next = it } }.also { model.reset() }
    }

    @Test
    fun `a graph that can give its last scores alone gives all of them when not asked`() {
        val plain = decoder()
        val graph = assertNotNull(OnnxLastScores.of(plain))
        fun scores(bytes: ByteArray, check: (OrtSession) -> Unit = {}) = OrtSessions.env.createSession(bytes).use { s ->
            check(s)
            val feeds = mapOf("input_ids" to ids(1, 2, 3), "attention_mask" to ones(3), "past_key_values.0.key" to OrtFeeds.empty(longArrayOf(1, 1, 0, 1), null))
            try { s.run(feeds).use { (it.get("logits").get() as OnnxTensor).run { info.shape.toList() to floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get).toList() } } } }
            finally { feeds.values.forEach { it.close() } }
        }
        val whole = scores(plain)
        assertEquals(listOf(1L, 3L, TinyOnnx.WORDS.size.toLong()), whole.first)
        assertEquals(whole, scores(graph) { assertEquals(setOf("input_ids", "attention_mask", "past_key_values.0.key"), it.inputNames, "no input more to feed") })
    }

    @Test
    fun `a graph of another kind, or no graph, is left as it is`() {
        assertNull(OnnxLastScores.of(TinyOnnx.decoder()), "its scores are made by no layer known")
        assertNull(OnnxLastScores.of(TinyOnnx.encoder()))
        assertNull(OnnxLastScores.of(TinyOnnx.crossDecoder()), "no cache")
        assertNull(OnnxLastScores.of(dir.put("broken.onnx", "no graph at all")))
        assertNull(OnnxLastScores.of(dir.put("cut.onnx", decoder().let { it.copyOf(it.size / 2) })))
        assertNull(OnnxLastScores.of(File(dir, "missing.onnx")))
    }

    /** In normal memory, so that every system tests the calls themselves, GPU or not */
    @Test
    fun `a run keeps its outputs, takes them back, and gives the last row`() {
        assertTrue(OrtBinding.available, "ONNX Runtime's Java objects keep their handles where they did")
        OrtSessions.env.createSession(assertNotNull(OnnxLastScores.of(decoder()))).use { s -> OrtSession.RunOptions().use { options ->
            var closed = 0
            fun run(feeds: Map<String, OnnxTensor>, past: OrtBinding.Kept?, scores: String?) =
                try { OrtBinding.run(s, options, feeds, past, mapOf("past_key_values.0.key" to "present.0.key"), listOf("present.0.key"), scores, gpu = false) { closed++ } }
                finally { feeds.values.forEach { it.close() } }
            val first = run(mapOf("input_ids" to ids(1, 2), "attention_mask" to ones(2), "past_key_values.0.key" to OrtFeeds.empty(longArrayOf(1, 1, 0, 1), null)), null, null)
            assertNull(first.last, "not asked for")
            for (from in listOf(0L, -1L)) run(mapOf("input_ids" to ids(2, 3), "attention_mask" to ones(4), OnnxLastScores.FROM to OrtFeeds.tensor(longArrayOf(from), longArrayOf(1), null)), first.kept, "logits").use { second ->
                assertEquals(List(TinyOnnx.WORDS.size) { if (it == 4) 10f else 0f }, second.last!!.toList(), "after word 3 comes word 4")
            }
            first.close()
            first.close()
            assertEquals(3, closed, "each once")
            assertFailsWith<IllegalStateException> { first.kept["present.0.key"] }
            val refused = mapOf("input_ids" to ids(1))
            assertTrue(assertFailsWith<OrtException> { run(refused, null, "logits") }.message!!.isNotBlank(), "what ONNX Runtime says of it")
        } }
    }

    @Test
    fun `on the GPU it writes what it does on the CPU, with all its scores or the last`() {
        val prompt = longArrayOf(1, 2, 3, 1, 2, 3, 1, 2)
        for ((graph, last) in listOf(decoder() to true, TinyOnnx.decoder(positions = false) to false)) {
            val onCpu = OrtDecoder("cpu", OrtSessions.open("cpu", dir.put("cpu.onnx", graph).path)).use { write(it, prompt, 4) }
            assertEquals(listOf(3L, 4L, 5L, 6L), onCpu)
            val session = session(graph)
            assertEquals(last, session.givesLastScores)
            OrtDecoder("gpu", session).use { model ->
                assertEquals(if (last) 512 else TextModels.promptChunk, model.stride)
                repeat(2) { assertEquals(onCpu, write(model, prompt, 4), "and again after a reset") }
            }
        }
    }

    /** VEKTOR_TEST_GPU=none: a machine without a GPU, whose plugin is there and loads nonetheless */
    @Test
    fun `without a GPU it says so, and what to do`() {
        assumeTrue(System.getenv("VEKTOR_TEST_GPU") == "none")
        val why = assertFailsWith<IllegalStateException> { OrtSessions.open("nowhere", dir.put("nowhere.onnx", decoder()).path, gpu = true) }.message!!
        assertContains(why, if (System.getProperty("os.name").startsWith("Linux")) "apt install libvulkan1" else "finds no GPU on this machine")
        assertContains(why, "Without --gpu it runs on the CPU")
    }

    @Test
    fun `tensors given to a model on the GPU give every row still`() {
        val session = session(decoder())
        try {
            val feeds = mapOf("input_ids" to ids(1, 2, 3), "attention_mask" to ones(3), "past_key_values.0.key" to OrtFeeds.empty(longArrayOf(1, 1, 0, 1), null))
            session.run(feeds).use { assertEquals(listOf(1L, 3L, TinyOnnx.WORDS.size.toLong()), (it.get("logits").get() as OnnxTensor).info.shape.toList()) }
            feeds.values.forEach { it.close() }
        } finally { session.cancel() }
    }

    @Test
    fun `a session closed between two words gives back what it kept, and the next word says so`() {
        val session = session(decoder())
        val model = OrtDecoder("gpu", session)
        model.step(longArrayOf(1, 2), 0)
        session.cancel()
        assertFailsWith<CancellationException> { model.step(longArrayOf(3), 2) }
        model.close()
    }

    @Test
    fun `models write on one GPU at the same time`() {
        val models = List(3) { OrtDecoder("gpu$it", session(decoder(), "gpu-text-$it")) }
        val pool = Executors.newFixedThreadPool(3)
        try {
            models.map { model -> pool.submit<Boolean> { (1..15).all { write(model, longArrayOf(1, 2, 3, 1), 4) == listOf(2L, 3L, 4L, 5L) } } }.forEach { assertTrue(it.get()) }
        } finally {
            pool.shutdown()
            models.forEach { it.close() }
        }
    }

    @Test
    fun `an answer on the GPU is the model's, its prompt longer than a part`() {
        dir.put("genai_config.json", """{"model":{"type":"qwen2","eos_token_id":[${TinyOnnx.END}],"decoder":{"filename":"model.onnx"}}}""")
        dir.put("tokenizer.json", TinyOnnx.tokenizer())
        dir.put("tokenizer_config.json", """{"chat_template":"{{ messages }}"}""")
        dir.put("model.onnx", decoder())
        session(decoder(), "probe").cancel()
        onGpu { TextModel("t", dir) }.use {
            assertEquals(listOf("three four"), it.inference("""{"messages":[{"role":"user","content":"${"one two ".repeat(700).trim()}"}],"temperature":0,"max_tokens":20}"""))
        }
    }

    @Test
    fun `the best scores are those a sort gives, equals in their order`() {
        val random = Random(7)
        repeat(200) { round ->
            val scores = FloatArray(1 + random.nextInt(300)) { if (round % 2 == 0) random.nextInt(9).toFloat() else random.nextFloat() }
            for (count in listOf(1, 5, 40)) assertEquals(scores.indices.sortedByDescending { scores[it] }.take(count), TextModel.best(scores, count))
        }
    }
}
