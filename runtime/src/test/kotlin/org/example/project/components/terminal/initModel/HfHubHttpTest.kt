package org.example.project.components.terminal.initModel

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.example.project.components.terminal.window.controller.huggingFace.HfException
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.huggingFace.HfProblem
import org.example.project.components.terminal.window.controller.huggingFace.HfSearchFormat
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

/** What the Hub's client does over HTTP: where the token goes, a cancel while an answer is still coming, a Hub that isn't there */
class HfHubHttpTest {
    private val asked = CopyOnWriteArrayList<Pair<String, String?>>()
    private val begun = CountDownLatch(1)
    private val over = CountDownLatch(1)
    private val threads = Executors.newCachedThreadPool()
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        executor = threads
        createContext("/") { exchange ->
            asked += exchange.requestURI.path to exchange.requestHeaders.getFirst("Authorization")
            when (exchange.requestURI.path) {
                // The Hub's own address, sent on to another host
                "/api/models" -> {
                    exchange.responseHeaders.add("Location", "http://localhost:${address.port}/storage")
                    exchange.sendResponseHeaders(302, -1)
                }
                "/storage" -> "[]".toByteArray().let { exchange.sendResponseHeaders(200, it.size.toLong()); exchange.responseBody.write(it) }
                // Half an answer, and no more
                else -> {
                    exchange.sendResponseHeaders(200, 1_000)
                    exchange.responseBody.apply { write("[".toByteArray()); flush() }
                    begun.countDown()
                    over.await()
                }
            }
            exchange.close()
        }
        start()
    }

    @AfterTest
    fun stop() {
        over.countDown()
        server.stop(0)
        threads.shutdownNow()
    }

    private fun hub(base: String) = HfHub(HfHub.client(), base, token = "secret")

    @Test
    fun theTokenStaysWithTheHubWhenItSendsTheRequestOn() = runBlocking {
        hub("http://127.0.0.1:${server.address.port}").searchModels("x", HfSearchFormat.AnyFormat)
        assertEquals(listOf("/api/models" to "Bearer secret", "/storage" to null), asked.toList())
    }

    @Test
    fun aCancelEndsAnAnswerThatStoppedComing() = runBlocking {
        val search = async(Dispatchers.Default) { hub("http://127.0.0.1:${server.address.port}/stalls").searchModels("x", HfSearchFormat.AnyFormat) }
        begun.await()
        withTimeout(5_000) { search.cancelAndJoin() }
        assertEquals(true, search.isCancelled)
    }

    @Test
    fun aHubThatIsNotThereIsSaidAsOffline() = runBlocking {
        val port = server.address.port
        server.stop(0)
        val e = assertFailsWith<HfException> { hub("http://127.0.0.1:$port").searchModels("x", HfSearchFormat.AnyFormat) }
        assertEquals(HfProblem.OFFLINE, e.problem)
    }
}
