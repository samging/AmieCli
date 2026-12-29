package org.example.project.components.terminal.initMod

import java.io.File
import java.net.Socket
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.util.Base64
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.integrations.amiePilot.Seen
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
import org.example.project.components.terminal.window.controller.runtime.Adapter
import org.example.project.components.terminal.window.controller.runtime.AdapterSettings
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.components.terminal.window.controller.runtime.ModelAdapter

/** An application asks one address while the models behind it change. */
class AdaptersTest {
    private open class Model(val does: Set<String> = setOf("run", "classify"), val answers: (String) -> List<String> = { emptyList() }) : InteractionModel {
        val closed = AtomicBoolean()
        override val abilities get() = does
        override fun inference(text: String): List<String> = check(!closed.get()) { "asked after its close" }.let { answers(text) }
        override fun getStatus(): Any = "ok"
        override fun close() { check(closed.compareAndSet(false, true)) { "closed twice" } }
    }

    private val dir = kotlin.io.path.createTempDirectory("adapters").toFile()
    private val before = Adapters.folder
    private val models = HashMap<String, () -> InteractionModel>()
    private val made = HashMap<String, InteractionModel>()
    private val png = Base64.getDecoder().decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")

    @BeforeTest fun start() { Adapters.folder = { dir } }

    @AfterTest fun stop() { Adapters.closeAll(); Adapters.folder = before; dir.deleteRecursively() }

    private fun open(model: String, settings: AdapterSettings = AdapterSettings("app", model, port = 0)): Adapter =
        Adapters.open(settings) { name, _ -> Adapter.Opened((models[name] ?: throw IllegalArgumentException("no model '$name'"))().also { made[name] = it }, own = true) }

    private fun send(url: String, method: String, body: ByteArray, vararg headers: String): Pair<Int, JsonObject> {
        val request = HttpRequest.newBuilder(URI(url)).method(method, HttpRequest.BodyPublishers.ofByteArray(body)).apply { if (headers.isNotEmpty()) headers(*headers) }.build()
        val answer = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
        return answer.statusCode() to (answer.body().takeIf { it.isNotEmpty() }?.let { Json.parseToJsonElement(it).jsonObject } ?: JsonObject(emptyMap()))
    }

    private fun Adapter.post(body: String, vararg headers: String) = send(url, "POST", body.toByteArray(), "Content-Type", "application/json", *headers)
    private fun Adapter.change(body: String) = send(url.removeSuffix("predict") + "model", "PUT", body.toByteArray())
    private fun JsonObject.word(key: String) = (this[key] as JsonPrimitive).content

    private fun intents(label: String) = Model { listOf("$label:0.9", "other:0.1") }

    private fun vision() = object : Model(setOf("run", "image")) {
        override val inputs = listOf(TensorSpec("pixels", listOf(-1, 3, 2, 2), "float32"))
        override fun see(file: File): Seen { check(file.readBytes().contentEquals(png)); return Seen(emptyMap(), listOf("cat:0.8", "dog:0.2")) }
        override fun run(feeds: Map<String, Any>) = mapOf("sum" to Tensor.of(floatArrayOf((feeds.getValue("pixels") as Tensor).floats().sum()), 1, 1))
    }

    @Test
    fun theAddressStaysAndTheModelChanges() {
        models["greetings"] = { intents("hello") }
        models["vision"] = ::vision
        val adapter = open("greetings")
        val url = adapter.url
        // An application that sends all it has: each model takes what it can
        val both = """{"text": "hi", "image": "data:image/png;base64,${Base64.getEncoder().encodeToString(png)}"}"""
        adapter.post(both).let { (status, reply) -> assertEquals(200, status); assertEquals("hello", reply.word("answer")); assertEquals("greetings", reply.word("model")) }

        val (status, changed) = adapter.change("""{"model": "vision"}""")
        assertEquals(200, status, changed.toString())
        assertEquals("greetings", changed.word("before"))
        assertEquals(url, adapter.url)
        assertTrue((made["greetings"] as Model).closed.get(), "the model before is closed")
        adapter.post(both).let { (_, reply) -> assertEquals("cat", reply.word("answer")); assertEquals(2, (reply["predictions"] as JsonArray).size) }
        // The bytes of a file as they are, and tensors
        assertEquals("cat", send(url, "POST", png).second.word("answer"))
        val (_, sum) = adapter.post("""{"inputs": {"pixels": [[[1,2],[3,4]],[[1,1],[1,1]],[[0,0],[0,0.5]]]}}""")
        assertEquals("[14.5]", sum["outputs"]!!.jsonObject["sum"]!!.jsonObject["data"].toString())
        // What was kept starts again with the model it had
        assertEquals("vision", Adapters.saved("app")!!.model)
    }

    @Test
    fun whatRunsEndsOnTheModelBefore() {
        val asked = CountDownLatch(1); val go = CountDownLatch(1)
        models["slow"] = { Model { asked.countDown(); go.await(10, TimeUnit.SECONDS); listOf("old:0.9") } }
        models["next"] = { intents("new") }
        val adapter = open("slow")
        val running = CompletableFuture.supplyAsync { adapter.post("""{"text": "a"}""") }
        assertTrue(asked.await(10, TimeUnit.SECONDS))
        adapter.use("next")
        // The new one answers at once, though the old one still runs
        assertEquals("new", adapter.post("""{"text": "b"}""").second.word("answer"))
        assertFalse((made["slow"] as Model).closed.get(), "not closed under the request on it")
        go.countDown()
        assertEquals("old", running.get(10, TimeUnit.SECONDS).second.word("answer"))
        Thread.sleep(50)
        assertTrue((made["slow"] as Model).closed.get(), "closed after its last request")
    }

    @Test
    fun noRequestIsLostWhileModelsChange() {
        models["a"] = { intents("a") }
        models["b"] = { intents("b") }
        val adapter = open("a")
        val stop = AtomicBoolean(); val answered = AtomicInteger()
        val clients = List(4) { CompletableFuture.supplyAsync { while (!stop.get()) { val (status, reply) = adapter.post("""{"text": "x"}"""); check(status == 200) { "$status $reply" }; answered.incrementAndGet() } } }
        // An answer after each change, however fast this machine is
        repeat(60) {
            adapter.use(if (it % 2 == 0) "b" else "a", keep = it % 3 == 0)
            val before = answered.get(); val patience = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
            while (answered.get() == before && System.nanoTime() < patience) Thread.sleep(1)
        }
        stop.set(true)
        clients.forEach { it.get(10, TimeUnit.SECONDS) }
        assertTrue(answered.get() >= 60, "${answered.get()} answers")
        assertEquals(60, adapter.switches)
    }

    @Test
    fun theFieldsChangeWhileItAnswers() {
        models["a"] = { intents("a") }
        models["b"] = { intents("b") }
        val adapter = open("a")
        assertEquals(400, adapter.post("""{"review": "x"}""").first)
        assertEquals(200, adapter.change("""{"fields": {"review": "text"}}""").first)
        assertFalse((made["a"] as Model).closed.get(), "the model stays open")
        assertEquals("a", adapter.post("""{"review": "x"}""").second.word("answer"))
        assertEquals(200, adapter.change("""{"model": "b", "fields": {"comment": "text"}}""").first)
        assertEquals("b", adapter.post("""{"comment": "x"}""").second.word("answer"))
        // A name for nothing it takes changes nothing, nor does a model that isn't there with a good one
        assertEquals(400, adapter.change("""{"fields": {"review": "smell"}}""").first)
        assertEquals(409, adapter.change("""{"model": "missing", "fields": {"review": "text"}}""").first)
        assertEquals("b", adapter.post("""{"comment": "x"}""").second.word("answer"))
        assertEquals(mapOf("comment" to "text"), Adapters.saved("app")!!.fields)
    }

    @Test
    fun itChangesWhileEveryAnswerTakesLong() {
        val asked = CountDownLatch(8); val go = CountDownLatch(1)
        models["slow"] = { Model { asked.countDown(); go.await(20, TimeUnit.SECONDS); listOf("old:0.9") } }
        models["next"] = { intents("new") }
        val adapter = open("slow")
        val running = List(12) { CompletableFuture.supplyAsync({ adapter.post("""{"text": "a"}""") }, { Thread(it).start() }) }
        assertTrue(asked.await(10, TimeUnit.SECONDS))
        val status = CompletableFuture.supplyAsync { send(adapter.url.removeSuffix("/predict"), "GET", ByteArray(0)) }
        assertEquals("slow", status.get(5, TimeUnit.SECONDS).second.word("model"))
        val changed = CompletableFuture.supplyAsync { adapter.change("""{"model": "next"}""") }
        assertEquals(200, changed.get(5, TimeUnit.SECONDS).first)
        go.countDown()
        val answers = running.map { it.get(20, TimeUnit.SECONDS) }
        assertTrue(answers.all { it.first == 200 }, "none is lost")
        assertEquals(listOf(8, 4), listOf("old", "new").map { a -> answers.count { it.second.word("answer") == a } }, "those that waited go to the new one")
    }

    @Test
    fun aModelThatDoesNotOpenChangesNothing() {
        models["good"] = { intents("good") }
        val adapter = open("good")
        val (status, reply) = adapter.change("""{"model": "missing"}""")
        assertEquals(409, status)
        assertTrue("goes on answering" in reply.word("error"))
        assertEquals("good", adapter.post("""{"text": "x"}""").second.word("answer"))
        // No file of this machine is opened for whoever asks
        assertEquals(400, adapter.change("""{"model": "/tmp/model.onnx"}""").first)
        assertEquals("good", adapter.model)
    }

    @Test
    fun aModelKeptIsNotOpenedAgain() {
        val opened = AtomicInteger()
        models["a"] = { opened.incrementAndGet(); intents("a") }
        models["b"] = { intents("b") }
        val adapter = open("a")
        adapter.use("b", keep = true)
        assertEquals(listOf("a", "b"), adapter.loaded.sorted())
        adapter.use("a")
        assertEquals(1, opened.get())
        assertEquals(listOf("a"), adapter.loaded)
        // One a script holds is asked and never closed
        val mine = intents("mine")
        adapter.use(mine, "mine")
        assertEquals("mine", adapter.post("""{"text": "x"}""").second.word("answer"))
        adapter.close()
        assertFalse(mine.closed.get())
        assertTrue((made["a"] as Model).closed.get())
        assertEquals("a", Adapters.saved("app")!!.model)
    }

    @Test
    fun aRequestTheModelCanNotTakeSaysWhatItTakes() {
        models["vision"] = ::vision
        val adapter = open("vision", AdapterSettings("app", "vision", port = 0, fields = mapOf("picture_of_it" to "image")))
        adapter.post("""{"text": "hi"}""").let { (status, reply) -> assertEquals(422, status); assertTrue("takes image or inputs" in reply.word("error"), reply.toString()) }
        // Never a path, which would read this machine's files
        assertEquals(400, adapter.post("""{"image": "/etc/hosts"}""").first.let { if (it == 415) 400 else it })
        assertEquals(400, adapter.post("""{"other": 1}""").first)
        assertEquals(400, adapter.post("{").first)
        assertEquals(422, adapter.post("""{"inputs": [1, 2, 3]}""").first)
        assertEquals("cat", adapter.post("""{"picture_of_it": "${Base64.getEncoder().encodeToString(png)}"}""").second.word("answer"))
        assertEquals(405, send(adapter.url, "GET", ByteArray(0)).first)
    }

    @Test
    fun onlyThisMachineAsks() {
        models["a"] = { intents("a") }
        val adapter = open("a")
        assertEquals(403, adapter.post("""{"text": "x"}""", "Origin", "https://example.com").first)
        assertEquals(200, adapter.post("""{"text": "x"}""", "Origin", "http://localhost:3000").first)
        // A name of someone else's pointed at this machine
        val at = URI(adapter.url)
        val line = Socket("127.0.0.1", at.port).use { s ->
            s.getOutputStream().write("GET /adapters/app HTTP/1.1\r\nHost: example.com\r\nConnection: close\r\n\r\n".toByteArray()); s.getInputStream().bufferedReader().readLine()
        }
        assertTrue("403" in line, line)
        assertFailsWith<IllegalArgumentException> { open("a", AdapterSettings("open", "a", host = "0.0.0.0", port = 0)) }
        val keyed = open("a", AdapterSettings("keyed", "a", port = 0, apiKey = "secret"))
        assertEquals(401, keyed.post("""{"text": "x"}""").first)
        assertEquals(200, keyed.post("""{"text": "x"}""", "Authorization", "Bearer secret").first)
    }

    @Test
    fun theServeAddressCanBeKept() {
        models["a"] = { intents("a") }
        val adapter = open("a", AdapterSettings("app", "a", port = 0, path = "/models/greetings/predict"))
        assertTrue(adapter.url.endsWith("/models/greetings/predict"), adapter.url)
        assertEquals("a", adapter.post("""{"text": "x"}""").second.word("answer"))
    }

    @Test
    fun aModelNotOnExecuTorchSaysSo() {
        val adapter = Adapters.open(AdapterSettings("app", "a", port = 0)) { _, optim -> Adapter.Opened(intents("a"), own = true, note = if (optim) "runs on ONNX Runtime, not ExecuTorch: why" else null) }
        assertFalse("note" in send(adapter.url.removeSuffix("/predict"), "GET", ByteArray(0)).second)
        assertTrue("why" in adapter.change("""{"model": "a", "optim": true}""").second.word("note"))
    }

    @Test
    fun numbersTakeTheInputsShapeAndType() {
        fun tensor(json: String, vararg shape: Long, type: String = "float32") = ModelAdapter.tensor(Json.parseToJsonElement(json), TensorSpec("x", shape.toList(), type))
        assertEquals(listOf(1L, 4L), tensor("[1,2,3,4]", -1, 4).shape)
        assertEquals(listOf(1L, 2L, 2L), tensor("[[1,2],[3,4]]", -1, 2, 2).shape)
        assertEquals(listOf(2L, 2L), tensor("""{"shape": [2,2], "data": [1,2,3,4]}""", -1, 2).shape)
        assertContentEquals(longArrayOf(1, 0), tensor("[true, 0]", 1, 2, type = "int64").data as LongArray)
        assertFailsWith<IllegalArgumentException> { tensor("[[1,2],[3]]", -1, 2) }
        assertFailsWith<IllegalArgumentException> { tensor("[1.5]", 1, 1, type = "int64") }
        assertFailsWith<IllegalArgumentException> { tensor("""{"shape": [3], "data": [1]}""", 3) }
    }
}
