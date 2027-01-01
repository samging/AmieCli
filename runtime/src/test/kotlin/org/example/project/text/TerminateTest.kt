package org.example.project.text

import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import org.example.project.components.terminal.window.controller.modules.ModelJobs
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.text.TinyOnnx.Companion.put
import org.vektor.api.VInterp
import vektor.InteractionModel
import vektor.terminate
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CompletableFuture
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit.SECONDS
import kotlin.test.*

/** terminate leaves a model that is answering to go on, and says so with the JDK's own IllegalStateException */
class TerminateTest {
    private val dir = Files.createTempDirectory("terminate").toFile()
    private val name = "busy-${System.nanoTime()}"

    @AfterTest fun clean() {
        ModelSessions.closeAll()
        dir.deleteRecursively()
    }

    /** Answers once [go] is let go of; [cut] when it was closed or stopped before */
    private class Slow : InteractionModel {
        val started = CountDownLatch(1)
        val go = CountDownLatch(1)
        @Volatile var closed = false
        @Volatile var cut = false
        override fun inference(text: String): List<String> {
            started.countDown()
            try { go.await() } catch (e: InterruptedException) { cut = true; throw e }
            cut = closed
            return listOf("answer to $text")
        }
        override fun getStatus(): Any = "ok"
        override fun close() { closed = true }
    }

    private fun session(model: InteractionModel, name: String = this.name): ModelSession = ModelSessions.acquire(name, "text model", File(dir, "$name.log")) { model }.first

    /** The JDK's own class, not one below it: a CancellationException is one too, and a script takes that for a stop */
    private fun illegalState(block: () -> Unit): String = assertFails(block).also { assertEquals(IllegalStateException::class, it::class, "$it") }.message!!

    @Test
    fun `a model that is answering goes on and stays open, and can be terminated after`() {
        val slow = Slow()
        val session = session(slow)
        val answer = CompletableFuture.supplyAsync { session.inference("one") }
        assertTrue(slow.started.await(10, SECONDS))
        for (what in listOf(name, "#${session.id}", "model:${session.id}")) {
            val said = illegalState { terminate(what) }
            assertTrue("'$name' (#${session.id}) is answering" in said && "the run goes on" in said, said)
        }
        assertFalse(session.closed || slow.closed)
        slow.go.countDown()
        assertEquals(listOf("answer to one"), answer.get(10, SECONDS))
        assertFalse(slow.cut)
        assertEquals(listOf("answer to two"), session.inference("two"), "still open")
        assertEquals(1, terminate(name))
        assertTrue(slow.closed)
        assertTrue("is closed" in illegalState { session.inference("three") })
        assertEquals(0, terminate(name), "nothing is left of it")
    }

    @Test
    fun `an answer in the background isn't stopped by its model's name`() {
        val slow = Slow()
        val session = session(slow)
        val job = ModelJobs.start(session, "one")
        assertTrue(slow.started.await(10, SECONDS))
        illegalState { terminate(name) }
        slow.go.countDown()
        assertEquals(listOf("answer to one"), job.await(10_000))
        assertFalse(slow.cut)
    }

    @Test
    fun `a model on ExecuTorch goes by its own name too`() {
        for (on in listOf("executorch", "executorch, bounded", "executorch, gpu")) {
            val slow = Slow()
            session(slow, "$name ($on)")
            assertEquals(1, terminate(name), on)
            assertTrue(slow.closed)
        }
    }

    @Test
    fun `all closes the idle ones and says which goes on`() {
        val slow = Slow()
        val idle = Slow()
        val busy = session(slow)
        session(idle, "$name-idle")
        val answer = CompletableFuture.supplyAsync { busy.inference("one") }
        assertTrue(slow.started.await(10, SECONDS))
        val said = illegalState { terminate("all") }
        assertTrue("'$name' (#" in said.substringBefore("closed:") && "$name-idle" in said.substringAfter("closed:"), said)
        assertTrue(idle.closed)
        assertFalse(slow.closed)
        slow.go.countDown()
        assertEquals(listOf("answer to one"), answer.get(10, SECONDS))
        assertTrue(HeadlessVektor.terminateAll() >= 1)
        assertTrue(slow.closed)
    }

    @Test
    fun `another process is told why, and nothing is closed there`() {
        VInterp.amp()
        val slow = Slow()
        val session = session(slow)
        val answer = CompletableFuture.supplyAsync { session.inference("one") }
        assertTrue(slow.started.await(10, SECONDS))
        val said = LiveSessions.ask(LiveSessions.socket(), "terminate $name")!!
        assertTrue("\"closed\":0" in said && "is answering" in said, said)
        assertTrue("is answering" in illegalState { LiveSessions.terminate(ProcessHandle.current().pid(), name) })
        slow.go.countDown()
        answer.get(10, SECONDS)
        assertEquals(1, LiveSessions.terminate(ProcessHandle.current().pid(), name))
    }

    @Test
    fun `a text is one answer from its first word to its last, and a terminated model says so`() {
        val folder = File(dir, name).apply {
            put("model.onnx", TinyOnnx.decoder()); put("tokenizer.json", TinyOnnx.tokenizer()); put("config.json", """{"eos_token_id":${TinyOnnx.END}}""")
        }
        val model = openOnnxModel(folder.resolve("model.onnx").toPath(), listOf(folder))
        val open = model.ortSession!!
        try {
            assertEquals(0, open.running)
            // Between two words no run of ONNX Runtime is going on
            open.answering {
                assertEquals(1, open.running)
                assertTrue("is answering" in illegalState { terminate("ort:${open.id}") })
                assertFalse(open.isCancelled)
                assertEquals(1, model.inference("one").size)
            }
            assertEquals(0, open.running)
            assertEquals(1, terminate("ort:${open.id}"))
            assertTrue("was terminated; open the model again" in illegalState { model.inference("one") })
        } finally { model.close() }
        assertTrue(OrtSessions.all.none { it.id == open.id })
    }
}
