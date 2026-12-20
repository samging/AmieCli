package org.amie.api

import kotlinx.serialization.json.Json
import org.example.project.components.terminal.initMod.JavaFixtures
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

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
    fun onlyListAndTerminateAreAnswered() {
        AmieModels.amp()
        assertTrue(LiveSessions.ask(LiveSessions.socket(), "run rm -rf /")!!.contains("error"))
    }
}
