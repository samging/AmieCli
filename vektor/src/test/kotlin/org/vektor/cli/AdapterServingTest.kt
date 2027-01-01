package org.vektor.cli

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.runtime.Adapters
import java.io.File
import java.net.ServerSocket
import java.net.URI
import java.net.http.*
import java.util.Base64
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.*

/** `vektor adapter` and `vektor served` around an address that answers, with graphs that give back what they get */
class AdapterServingTest {
    private val stamp = System.nanoTime()
    private val name = "app-$stamp"
    private val models = listOf("same-a-$stamp", "same-b-$stamp")
    private val identity = Base64.getDecoder().decode("CAg6RQoWCgF4EgF5GgRzYW1lIghJZGVudGl0eRIBZ1oTCgF4Eg4KDAgBEggKAggBCgIIAmITCgF5Eg4KDAgBEggKAggBCgIIAkICEBE=")

    @BeforeTest fun start() {
        testAmp()
        models.forEach { m -> File(ModelFolders.amp.typeDir(ModelFolders.ModelType.ofWord("onnx")!!), m).run { mkdirs(); File(this, "model.onnx").writeBytes(identity) } }
    }
    @AfterTest fun stop() {
        Adapters.closeAll()
        Adapters.forget(name)
        models.forEach { m -> ModelFolders.amp.typesOf(m).forEach { it.second.deleteRecursively() } }
    }

    private fun Printed.ok(vararg parts: String) = also { assertEquals(Vektor.EXIT_OK, code, out + err); parts.forEach { p -> assertTrue(p in out, "$p in\n$out") } }
    private fun Printed.fails(part: String) = also { assertNotEquals(Vektor.EXIT_OK, code, out); assertTrue(part in err, "$part in\n$err") }

    private fun post(url: String, body: String): Pair<Int, String> = HttpClient.newHttpClient().use { c ->
        c.send(HttpRequest.newBuilder(URI(url)).header("Content-Type", "application/json").POST(HttpRequest.BodyPublishers.ofString(body)).build(), HttpResponse.BodyHandlers.ofString()).let { it.statusCode() to it.body() }
    }

    @Test
    fun `an adapter is served, changed, listed and stopped by its commands`() {
        val (first, second) = models
        val port = ServerSocket(0).use { it.localPort }
        lateinit var printed: Printed
        // printed() swaps the process's output, so the server's own lines are read once it has ended
        val serving = thread { printed = vektor("adapter serve $name $first --port $port") }
        val until = System.nanoTime() + TimeUnit.SECONDS.toNanos(30)
        while (Adapters.all.none { it.name == name } && serving.isAlive && System.nanoTime() < until) Thread.sleep(20)
        val url = Adapters.all.firstOrNull { it.name == name }?.url ?: run { serving.join(5000); fail(printed.out + printed.err) }

        assertEquals(200, post(url, """{"inputs":{"x":[1.5,2.5]}}""").first)
        // A body nested deeper than any stack is an error to the one who sent it, and the next is answered
        val deep = "[".repeat(200_000)
        assertTrue(post(url, "{\"inputs\":{\"x\":$deep}}").first in 400..499)
        assertEquals(200, post(url, """{"inputs":{"x":[3,4]}}""").first)

        vektor("adapter list").ok(name, first, "answering")
        vektor("served").ok("adapter", name, first)
        vektor("adapter use $name $second --keep").ok("answers with '$second' now, before it '$first'")
        vektor("served list").ok(second, "($first kept)")
        vektor("adapter use $name nobody-$stamp").fails("nobody-$stamp")
        // Its names change under it, by either command; its address doesn't
        vektor("adapter use $name --field data=inputs").ok("reads data as inputs")
        assertEquals(200, post(url, """{"data":{"x":[1.5,2.5]}}""").first)
        vektor("adapter serve $name $second --field numbers=inputs").ok("reads numbers as inputs")
        assertEquals(200, post(url, """{"numbers":{"x":[1.5,2.5]}}""").first)
        vektor("adapter serve $name").ok("answers already at $url")
        vektor("adapter serve $name --port ${port + 1}").fails("stop it first")
        vektor("adapter use $name --field data=smell").fails("smell")
        vektor("adapter list").ok(second)
        vektor("adapter remove $name").fails("stop it first")
        vektor("served stop nobody-$stamp").fails("Nothing called")
        vektor("served graph nobody-$stamp").fails("Nothing called")
        vektor("served stop adapter:$name").ok("Stopped the adapter $name")
        serving.join(30_000)
        assertFalse(serving.isAlive, "it ends once it was stopped")
        vektor("served").ok("not running")
        vektor("adapter use $name $first").ok("isn't running; it starts with '$first'")
        vektor("adapter remove $name").ok("is forgotten")
        vektor("adapter remove $name").fails("No adapter")
        vektor("adapter use $name $first").fails("No adapter")
    }

    @Test
    fun `what can't be served says why`() {
        vektor("adapter serve $name").fails("Which model answers first?")
        vektor("adapter serve $name m --port 0").fails("--port needs a number")
        vektor("adapter serve $name m --field a").fails("--field is yours=text")
        vektor("adapter serve $name nobody-$stamp --port ${ServerSocket(0).use { it.localPort }}").fails("nobody-$stamp")
        vektor("adapter serve $name ${models[0]} --host 0.0.0.0").fails("needs a key")
        assertTrue(Adapters.all.none { it.name == name })
    }
}
