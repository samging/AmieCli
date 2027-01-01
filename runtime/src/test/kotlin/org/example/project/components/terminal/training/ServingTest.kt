package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.runtime.*
import kotlinx.serialization.json.*
import java.net.ServerSocket
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import kotlin.test.*

/** A built model over HTTP: its answers, its lessons and retrains, and who it turns away */
class ServingTest {
    private val name = "serve-${System.nanoTime()}"
    private val port = ServerSocket(0).use { it.localPort }
    private val client = HttpClient.newHttpClient()

    @BeforeTest fun start() { buildTopics(name); ModelServer.embedderFor = { Topics } }

    @AfterTest fun stop() { ModelServer.stopAll(); ModelServer.embedderFor = { null }; deleteModule(name) }

    private fun serve(settings: ServingSettings = ServingSettings()) = settings.copy(port = port).also { assertTrue(ModelServer.start(name, it) { HeadModel(name) }) }

    private class Reply(val status: Int, val json: JsonObject, val headers: java.net.http.HttpHeaders) {
        fun word(key: String) = (json[key] as? JsonPrimitive)?.content
    }

    private fun ask(route: String, method: String = "POST", body: String = "", vararg headers: String): Reply {
        val request = HttpRequest.newBuilder(URI("http://127.0.0.1:$port/models/$name/$route")).method(method, HttpRequest.BodyPublishers.ofString(body))
            .apply { if (headers.isNotEmpty()) headers(*headers) }.build()
        val answer = client.send(request, HttpResponse.BodyHandlers.ofString())
        return Reply(answer.statusCode(), answer.body().takeIf { it.isNotEmpty() }?.let { Json.parseToJsonElement(it).jsonObject } ?: JsonObject(emptyMap()), answer.headers())
    }

    private val Reply.top get() = json["predictions"]!!.jsonArray.first().jsonObject["label"]!!.jsonPrimitive.content

    @Test
    fun aTextIsAnsweredHoweverItIsSent() {
        serve()
        assertEquals("lights", ask("predict", body = """{"text": "a bright lamp"}""").top)
        assertEquals("weather", ask("predict", body = "will it rain").top)
        val get = ask("predict?text=hello%20there", "GET")
        assertEquals("greeting", get.top)
        assertEquals("1", get.word("version"))
        assertNotNull(get.headers.firstValue("X-Request-Id").orElse(null))
        assertNull(get.json["abstained"])
        assertEquals(400, ask("predict", body = " ").status)
        assertEquals(405, ask("predict", "DELETE").status)
        val stats = ModelServer.stats(name)!!
        assertEquals(3, stats.requests); assertEquals(0, stats.errors)
        assertTrue(ModelServer.isListening(name) && ModelServer.anyListening && name in ModelServer.listening)
        // What it was asked is there to label, and the access log holds no text
        assertEquals(3, LabelQueue.served(moduleDir(name)).size)
        // Its line is written once the answer is sent, so the one who asked may look before it is there
        val until = System.nanoTime() + 10_000_000_000
        while (listOf("\t400\t", "\t405\t").any { status -> AccessLog.tail(name).none { status in it } } && System.nanoTime() < until) Thread.sleep(10)
        val log = AccessLog.tail(name)
        assertTrue(log.none { "bright lamp" in it || "hello" in it } && log.any { "\t400\t" in it }, log.joinToString("\n"))
        ModelServer.stop(name)
        assertFalse(readServing(name).enabled)
        assertTrue("stopped after 3 requests" in AccessLog.tail(name, 1).single())
        assertFails { ask("predict", body = "x") }
    }

    @Test
    fun underItsMinimumScoreItAbstains() {
        serve(ServingSettings(minScore = 0.999, fallbackLabel = "ask a person"))
        val unsure = ask("predict", body = "lamp and rain, hello")
        assertEquals("ask a person", unsure.top)
        assertEquals("true", unsure.word("abstained"))
        assertEquals(3, unsure.json["ranking"]!!.jsonArray.size)
        assertEquals(1, ModelServer.stats(name)!!.abstained)
        val sure = listOf("a" to 0.9, "b" to 0.1)
        assertEquals(false, ServingSettings(minScore = 0.5).gate(sure).abstained)
        assertEquals(emptyList(), ServingSettings(minScore = 0.95).gate(sure).predictions)
        assertFailsWith<IllegalArgumentException> { ServingSettings().with(null, null, null, null, 1.5, null) }
        assertNull(ServingSettings(minScore = 0.5, fallbackLabel = "x").with(null, null, null, null, 0.0, " ").let { it.minScore ?: it.fallbackLabel })
        assertEquals("/a/b/teach", ServingSettings(path = "a/b/").pathFor("m", "teach"))
    }

    @Test
    fun aKeyAnOriginASizeAndARate() {
        serve(ServingSettings(apiKey = "k3y", cors = listOf("https://app.example"), maxBodyBytes = 40, rateLimitPerMinute = 3))
        val key = arrayOf("Authorization", "Bearer k3y")
        assertEquals(401, ask("predict", body = "rain").status)
        assertEquals(401, ask("predict", "POST", "rain", "Authorization", "Bearer other").status)
        assertEquals(200, ask("predict", "POST", "rain", *key).status)
        assertEquals(413, ask("predict", "POST", "rain ".repeat(20), *key).status)
        val page = ask("predict", "POST", "rain", *key, "Origin", "https://app.example")
        assertEquals("https://app.example", page.headers.firstValue("Access-Control-Allow-Origin").get())
        assertEquals(403, ask("predict", "POST", "rain", *key, "Origin", "https://evil.example").status)
        assertEquals(204, ask("predict", "OPTIONS", "", "Origin", "https://app.example").status)
        val over = ask("predict", "POST", "rain", *key)
        assertEquals(429, over.status)
        assertTrue(over.headers.firstValue("Retry-After").get().toInt() in 1..60)
        assertEquals(5, ModelServer.stats(name)!!.refused)
        assertTrue(ModelServer.stats(name)!!.locked)
    }

    @Test
    fun theMinuteOfARateMovesOn() {
        var now = 0L
        val window = RequestWindow(2) { now }
        assertNull(window.take()); now = 10_000; assertNull(window.take())
        now = 20_000; assertEquals(40_000, window.take())
        now = 60_000; assertNull(window.take())
        assertEquals(10_000, window.take())
    }

    @Test
    fun lessonsChangeTheModelWhileItAnswers() {
        serve()
        assertEquals("idle", ask("retrain", "GET").word("status"))
        assertEquals(409, ask("retrain").status)
        assertEquals(400, ask("teach", body = """{"text": "x"}""").status)
        repeat(5) { assertEquals(200, ask("teach", body = """{"text": "play song number $it", "label": "music"}""").status) }
        assertEquals("lights", ask("teach", body = """{"text": "make it glow", "label": "LIGHTS"}""").word("label"))
        val queue = ask("teach", "GET")
        assertEquals("6", queue.word("labeled"))
        assertEquals("make it glow", queue.json["rows"]!!.jsonArray.first().jsonObject["text"]!!.jsonPrimitive.content)
        assertEquals("true", ask("teach", "DELETE", """{"text": "make it glow"}""").word("removed"))
        assertEquals("false", ask("teach?text=never", "DELETE").word("removed"))
        assertEquals(400, ask("teach", "DELETE").status)

        val done = ask("retrain?wait=true")
        assertEquals(200, done.status, done.json.toString())
        assertEquals("done", done.word("status")); assertEquals("2", done.word("to"))
        val answer = ask("predict", body = "play that song")
        assertEquals("music", answer.top); assertEquals("2", answer.word("version"))
        assertEquals(1, ModelServer.stats(name)!!.swaps)
        assertEquals("done", ask("retrain", "GET").word("status"))
    }

    @Test
    fun aModelThatCantOpenOrListenIsntServed() {
        assertFalse(ModelServer.start(name, ServingSettings(port = port)) { error("no head") })
        serve()
        val other = "$name-2"
        buildTopics(other)
        try {
            assertFalse(ModelServer.start(other, ServingSettings(port = port, path = "/models/$name")) { HeadModel(other) }, "the path is taken")
            assertTrue(ModelServer.start(other, ServingSettings(port = port)) { HeadModel(other) }, "one port, two models")
            ModelServer.stop(other)
            assertEquals("weather", ask("predict", body = "rain").top)
            ServerSocket(0, 1, java.net.InetAddress.getLoopbackAddress()).use { taken -> assertFalse(ModelServer.start(other, ServingSettings(port = taken.localPort)) { HeadModel(other) }) }
        } finally { deleteModule(other) }
        assertFalse(ModelServer.reload("no-such-model", ""))
    }
}
