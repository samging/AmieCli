package org.amie.api

import kotlinx.serialization.json.Json
import org.example.project.components.terminal.conversion.GraphViewer
import org.example.project.components.terminal.initMod.JavaFixtures
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.runtime.Adapter
import org.example.project.components.terminal.window.controller.runtime.AdapterSettings
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.components.terminal.window.controller.runtime.Served
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.net.StandardProtocolFamily
import java.net.UnixDomainSocketAddress
import java.nio.ByteBuffer
import java.nio.channels.ServerSocketChannel

/** The socket each process answers the interpreter on: its sessions listed and closed from outside, while it runs */
class LiveSessionsTest {
    private val json = Json { ignoreUnknownKeys = true }

    private fun list(): LiveSessions.Process =
        json.decodeFromString(LiveSessions.Process.serializer(), LiveSessions.ask(LiveSessions.socket(), "list")!!)

    @Test
    fun theSocketListsWhatIsOpenAndClosesItOnRequest() {
        AmieModels.amp()
        assertTrue("answering after AmieModels' first use", LiveSessions.answering)
        assertTrue(LiveSessions.socket().exists())
        JavaFixtures.model("live-model")
        AmieModels.script().ortStatic("live") { AmieModels.script().initMod("live-model") }
        val open = list().sessions.single { it.scope.endsWith("static live") }
        assertEquals(ProcessHandle.current().pid(), list().pid)
        assertTrue(list().label, list().label.startsWith("library "))

        val closed = LiveSessions.ask(LiveSessions.socket(), "terminate #${open.id}")
        assertEquals("""{"closed":1}""", closed)
        assertTrue("gone once terminated: ${list().sessions}", list().sessions.none { it.id == open.id && it.kind == open.kind })
    }

    @Test
    fun aSocketLeftByAProcessThatIsGoneIsRemoved() {
        AmieModels.amp()
        val dead = generateSequence(999_999_000L) { it + 1 }.first { !ProcessHandle.of(it).isPresent }
        val left = File(LiveSessions.dir(), "$dead.sock").apply { writeText("") }
        assertTrue(LiveSessions.others().none { it.pid == dead })
        assertFalse("removed: $left", left.exists())
    }

    @Test
    fun whatIsServedIsToldAndStoppedFromOutside() {
        AmieModels.amp()
        val folder = Adapters.folder
        val dir = kotlin.io.path.createTempDirectory("served").toFile()
        Adapters.folder = { dir }
        try {
            val opened = object : InteractionModel {
                override fun inference(text: String): List<String> = emptyList()
                override fun getStatus(): Any = "ok"
                override fun close() = Unit
            }
            val adapter = Adapters.open(AdapterSettings("told", "one", port = 0, apiKey = "hidden-key")) { _, _ -> Adapter.Opened(opened, own = true, note = "why") }
            val graph = GraphViewer.open(File(dir, "g.onnx").apply { writeText("x") }, netron = dir.apply { File(this, "index.html").writeText("") })
            val answer = LiveSessions.ask(LiveSessions.socket(), "served")!!
            assertFalse("no key in $answer", "hidden-key" in answer)
            val told = json.decodeFromString(Served.Process.serializer(), answer)
            assertEquals(ProcessHandle.current().pid(), told.pid)
            val entry = told.entries.single { it.kind == Served.ADAPTER }
            assertEquals(listOf("told", "one", adapter.url, "why", true), listOf(entry.name, entry.model, entry.url, entry.note, entry.locked))
            assertEquals(graph.url, told.entries.single { it.kind == Served.GRAPH }.url)
            // The list of sessions stays what an earlier amie reads
            assertFalse("told" in LiveSessions.ask(LiveSessions.socket(), "list")!!)

            assertEquals("""{"closed":1}""", LiveSessions.ask(LiveSessions.socket(), "unserve adapter:told"))
            assertEquals("""{"closed":0}""", LiveSessions.ask(LiveSessions.socket(), "unserve adapter:told"))
            assertEquals("""{"closed":1}""", LiveSessions.ask(LiveSessions.socket(), "unserve g.onnx"))
            graph.awaitClose()
            assertTrue(LiveSessions.served().single { it.pid == told.pid }.entries.none { it.name == "told" || it.name == "g.onnx" })
        } finally {
            Adapters.closeAll()
            GraphViewer.all.forEach { it.close() }
            Adapters.folder = folder
            dir.deleteRecursively()
        }
    }

    @Test
    fun aProcessThatDoesNotKnowServedIsLeftOut() {
        AmieModels.amp()
        // The one here that is alive for sure and isn't this one: the parent, answering as an earlier amie does
        val other = ProcessHandle.current().parent().get().pid()
        val file = File(LiveSessions.dir(), "$other.sock")
        ServerSocketChannel.open(StandardProtocolFamily.UNIX).use { channel ->
            channel.bind(UnixDomainSocketAddress.of(file.toPath()))
            Thread { runCatching { while (true) channel.accept().use { it.write(ByteBuffer.wrap("{\"error\":\"asks are list and terminate <what>\"}\n".toByteArray())) } } }.apply { isDaemon = true }.start()
            assertEquals(listOf(ProcessHandle.current().pid()), LiveSessions.served().map { it.pid })
        }
        file.delete()
    }

    @Test
    fun onlyWhatItKnowsIsAnswered() {
        AmieModels.amp()
        assertTrue(LiveSessions.ask(LiveSessions.socket(), "run rm -rf /")!!.contains("error"))
    }
}
