package org.example.project.components.terminal.initModel

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.huggingFace.HfListing
import org.example.project.components.terminal.window.controller.huggingFace.HfRepo
import org.example.project.components.terminal.window.controller.huggingFace.ImportedList
import java.io.File
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.io.path.createTempDirectory
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A big file over several connections: put together in order, resumed, from storage whose address expires or that sends no ranges */
class HfHubPiecesTest {
    private val bytes = Random(7).nextBytes(100_000)
    private val dir = createTempDirectory("pieces").toFile()
    private val threads = Executors.newCachedThreadPool()
    private val ranges = CopyOnWriteArrayList<String?>()
    private val tokens = CopyOnWriteArrayList<String?>()
    private val hubAsked = AtomicInteger()
    private var sendsRanges = true
    private var addressLasts = Int.MAX_VALUE
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        executor = threads
        createContext("/") { exchange ->
            exchange.use {
                val path = it.requestURI.path
                when {
                    path.startsWith("/a/b/resolve/") -> {
                        // Signed for a number of uses; the storage is another host, as the Hub's is
                        it.responseHeaders.add("Location", "http://localhost:${address.port}/storage/${hubAsked.incrementAndGet()}")
                        it.sendResponseHeaders(302, -1)
                    }
                    else -> {
                        val range = it.requestHeaders.getFirst("Range")
                        ranges += range
                        tokens += it.requestHeaders.getFirst("Authorization")
                        val use = uses.computeIfAbsent(path) { AtomicInteger() }.incrementAndGet()
                        if (use > addressLasts) { it.sendResponseHeaders(403, -1); return@use }
                        if (range == null || !sendsRanges) { it.sendResponseHeaders(200, bytes.size.toLong()); it.responseBody.write(bytes); return@use }
                        val (from, to) = range.removePrefix("bytes=").split('-').let { (a, b) -> a.toInt() to (b.toIntOrNull() ?: (bytes.size - 1)) }
                        it.sendResponseHeaders(206, (to - from + 1).toLong()); it.responseBody.write(bytes, from, to - from + 1)
                    }
                }
            }
        }
        start()
    }
    private val uses = java.util.concurrent.ConcurrentHashMap<String, AtomicInteger>()

    @AfterTest
    fun stop() { server.stop(0); threads.shutdownNow(); dir.deleteRecursively() }

    private fun fetch(part: Int = 0): ByteArray = runBlocking {
        val hub = HfHub(HfHub.client(), "http://127.0.0.1:${server.address.port}", token = "secret", pieces = HfHub.Pieces(from = 50_000, size = 7_000, connections = 4))
        val repo = HfRepo("a/b", "abc", listOf(HfFile("model.onnx", bytes.size.toLong())))
        val listing = HfListing.fromRepoFiles(repo.files)
        val folders = ModelFolders(dir)
        if (part > 0) ImportedList.stagingOf(folders, "m").let { it.mkdirs(); File(it, HfHub.PENDING).writeText("a/b@abc"); File(it, "model.onnx" + HfHub.PART).writeBytes(bytes.copyOf(part)) }
        val at = hub.downloadModel(repo, listing.pick(listing.defaultPick()!!), "m", folders)
        File(at, "model.onnx").readBytes()
    }

    @Test
    fun `the pieces make the file, and the token stays with the hub`() {
        assertContentEquals(bytes, fetch())
        assertEquals(15, ranges.size)
        assertTrue(ranges.all { it != null } && tokens.all { it == null })
        // The address is asked once, but for the pieces that began before it was known
        assertTrue(hubAsked.get() <= 4)
    }

    @Test
    fun `a part is gone on with`() {
        assertContentEquals(bytes, fetch(part = 20_000))
        assertTrue(ranges.none { it!!.removePrefix("bytes=").substringBefore('-').toInt() < 20_000 })
    }

    @Test
    fun `an address that expired is asked for again`() {
        addressLasts = 5
        assertContentEquals(bytes, fetch())
        assertTrue(hubAsked.get() > 1)
    }

    @Test
    fun `storage without ranges sends the file in one`() {
        sendsRanges = false
        assertContentEquals(bytes, fetch())
        assertNull(ranges.last())
    }
}
