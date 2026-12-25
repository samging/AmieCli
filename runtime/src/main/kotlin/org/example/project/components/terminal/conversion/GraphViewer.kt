package org.example.project.components.terminal.conversion

import org.example.project.util.deleteTree
import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.net.BindException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.URI
import java.net.URLDecoder
import java.net.URLEncoder
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.time.Duration
import java.time.Instant
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.zip.ZipInputStream

/**
 * A model's graph in the browser, drawn by Netron (https://github.com/lutzroeder/netron, MIT) from a server on this
 * machine only. Netron's own files are downloaded once, a pinned version checked by its SHA-256.
 *
 * Nothing about the model leaves the machine: Netron's page counts its users with Google Analytics and asks ipinfo.io
 * for their country, so it is served as a development build with its consent given, which does neither, and with a
 * policy under which the browser refuses any address but this server's.
 */
class GraphViewer private constructor(val model: File, private val netron: File, private val server: HttpServer, title: String) : AutoCloseable {
    val url: String get() = "http://localhost:${server.address.port}/"
    val startedAt: Instant = Instant.now()
    private val closed = CountDownLatch(1)

    /** What it is called among the graphs shown, its port added when another one has the name */
    val name: String = if (all.none { it.name == title }) title else "$title:${server.address.port}"

    private fun answer(exchange: HttpExchange) = exchange.use {
        // A page elsewhere can point a name of its own at 127.0.0.1; the browser then says that name here
        val host = it.requestHeaders.getFirst("Host").orEmpty().substringBeforeLast(':')
        if (host != "localhost" && host != "127.0.0.1") return@use it.sendResponseHeaders(403, -1)
        if (it.requestMethod != "GET" && it.requestMethod != "HEAD") return@use it.sendResponseHeaders(405, -1)
        val path = it.requestURI.rawPath
        if (path == "/" || path == "/index.html") return@use send(it, "text/html; charset=utf-8", page().toByteArray())
        val file = if (path.startsWith("/data/")) dataFile(path.removePrefix("/data/")) else File(netron, path.removePrefix("/")).takeIf { f -> f.parentFile == netron && f.isFile }
        if (file == null) return@use it.sendResponseHeaders(404, -1)
        send(it, if (path.startsWith("/data/")) "application/octet-stream" else TYPES[file.extension] ?: "application/octet-stream", file)
    }

    /** The model, or a file beside it, where ONNX keeps weights apart; nothing further away and nothing hidden */
    private fun dataFile(encoded: String): File? {
        val name = URLDecoder.decode(encoded.replace("+", "%2B"), Charsets.UTF_8)
        if (name.isEmpty() || name.startsWith(".") || '/' in name || '\\' in name) return null
        return File(model.parentFile, name).takeIf { it.isFile }
    }

    private fun page(): String {
        val name = model.name.replace("&", "&amp;").replace("\"", "&quot;").replace("<", "&lt;")
        val data = URLEncoder.encode(model.name, Charsets.UTF_8).replace("+", "%20")
        return File(netron, "index.html").readText()
            // 0.0.0 is a development build, which counts nothing; without a date it doesn't ask to be updated
            .replace(Regex("""<meta name="version" content="[^"]*">"""), Regex.escapeReplacement("""<meta name="version" content="0.0.0"><meta name="file" content="/data/$data"><meta name="identifier" content="$name">"""))
            .replace(Regex("""<meta name="date" content="[^"]*">"""), "")
    }

    private fun headers(exchange: HttpExchange, type: String) = exchange.responseHeaders.run {
        set("Content-Type", type)
        set("Cache-Control", "no-store")
        set("X-Content-Type-Options", "nosniff")
        set("Referrer-Policy", "no-referrer")
        set("Content-Security-Policy", POLICY)
        set("Set-Cookie", "consent=1; Path=/; SameSite=Strict")
    }

    private fun send(exchange: HttpExchange, type: String, bytes: ByteArray) {
        headers(exchange, type)
        val head = exchange.requestMethod == "HEAD"
        exchange.sendResponseHeaders(200, if (head) -1 else bytes.size.toLong())
        if (!head) exchange.responseBody.write(bytes)
    }

    private fun send(exchange: HttpExchange, type: String, file: File) {
        headers(exchange, type)
        val head = exchange.requestMethod == "HEAD" || file.length() == 0L
        exchange.sendResponseHeaders(200, if (head) -1 else file.length())
        if (!head) file.inputStream().use { it.copyTo(exchange.responseBody, 1 shl 16) }
    }

    /** Waits until it is closed, from here or from another terminal */
    fun awaitClose() = closed.await()

    override fun close() {
        open -= this
        server.stop(0)
        closed.countDown()
    }

    companion object {
        const val PORT = 8080
        private val open = CopyOnWriteArrayList<GraphViewer>()

        /** The graphs shown by this process now */
        val all: List<GraphViewer> get() = open.toList()
        const val VERSION = "9.4.1"
        private const val SHA256 = "44da71342c4deada4a59a603432103955b6a975e8ed2abb4464af3ad058baecc"
        private const val WHEEL = "https://files.pythonhosted.org/packages/2c/2a/78cbd10432255f7cfd5573262bc13cbca88331e58595a0cd36d3fa756bcc/netron-$VERSION-py3-none-any.whl"
        private const val POLICY = "default-src 'none'; script-src 'self'; worker-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
        private val TYPES = mapOf("html" to "text/html", "js" to "text/javascript", "css" to "text/css", "json" to "application/json", "ico" to "image/x-icon", "png" to "image/png", "svg" to "image/svg+xml")

        /** Where Netron's files are kept, beside the converters */
        val home: File get() = File(ModelConversions.addOn.parentFile, "netron/$VERSION")

        /** Serves the graph of [model], listed as [title]; without a [port], at [PORT] or, when that is taken, at a free one */
        fun open(model: File, port: Int? = null, netron: File = installed(), title: String = model.name): GraphViewer {
            require(model.isFile) { "No file at $model" }
            val here = InetAddress.getLoopbackAddress()
            val server = try {
                HttpServer.create(InetSocketAddress(here, port ?: PORT), 0)
            } catch (e: BindException) {
                if (port != null) throw IllegalStateException("Port $port is taken", e)
                HttpServer.create(InetSocketAddress(here, 0), 0)
            }
            val viewer = GraphViewer(model.absoluteFile, netron.absoluteFile, server, title)
            server.createContext("/") { runCatching { viewer.answer(it) } }
            server.executor = Executors.newFixedThreadPool(4) { Thread(it, "graph-viewer").apply { isDaemon = true } }
            server.start()
            open += viewer
            return viewer
        }

        /** Netron's files, downloaded the first time */
        fun installed(home: File = this.home): File {
            if (File(home, "index.html").isFile) return home
            val request = HttpRequest.newBuilder(URI(WHEEL)).timeout(Duration.ofMinutes(2)).build()
            val wheel = try {
                HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(20)).build().use { it.send(request, HttpResponse.BodyHandlers.ofByteArray()) }
            } catch (e: java.io.IOException) {
                throw IllegalStateException("Netron, which draws the graph, couldn't be downloaded: ${e.message ?: e.javaClass.simpleName}", e)
            }
            check(wheel.statusCode() == 200) { "Netron, which draws the graph, couldn't be downloaded: HTTP ${wheel.statusCode()}" }
            unpack(wheel.body(), home)
            return home
        }

        /** The page's files of the [wheel] into [home], all or none; one that isn't the pinned Netron is refused */
        internal fun unpack(wheel: ByteArray, home: File, sha256: String = SHA256) {
            val found = MessageDigest.getInstance("SHA-256").digest(wheel).joinToString("") { "%02x".format(it) }
            check(found == sha256) { "What was downloaded isn't Netron $VERSION (SHA-256 $found); nothing was installed" }
            home.parentFile.mkdirs()
            val staging = Files.createTempDirectory(home.parentFile.toPath(), ".netron").toFile()
            try {
                ZipInputStream(wheel.inputStream()).use { zip ->
                    generateSequence { zip.nextEntry }.forEach { entry ->
                        val name = entry.name.removePrefix("netron/")
                        // Flat, and without the package's Python: a name can't lead out of the folder
                        if (entry.name.startsWith("netron/") && '/' !in name && '\\' !in name && name.substringAfterLast('.') in TYPES) File(staging, name).outputStream().use { zip.copyTo(it) }
                    }
                }
                check(File(staging, "index.html").isFile) { "Netron $VERSION came without its page" }
                home.deleteTree()
                Files.move(staging.toPath(), home.toPath(), StandardCopyOption.ATOMIC_MOVE)
            } finally {
                staging.deleteTree()
            }
        }
    }
}
