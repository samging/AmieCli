package org.example.project.components.terminal.initModel

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.net.InetSocketAddress
import java.net.URLDecoder
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList

/**
 * A Hugging Face Hub on this machine, answering what the app asks of the real one: a repo's info
 * (`/api/models/<id>`), its file tree (`/api/models/<id>/tree/<sha>`) and its files (`/<id>/resolve/<sha>/<path>`),
 * a byte range of one too. Every file is listed with the hashes the Hub gives it (a git blob id, and an LFS SHA-256
 * for a model file), so the app's download checks them as it checks the Hub's.
 */
internal class FakeHub : AutoCloseable {
    private class Repo(val id: String, val files: Map<String, ByteArray>, val task: String?)

    private val repos = HashMap<String, Repo>()
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)

    /** The paths of the files that were downloaded, in order */
    val downloaded = CopyOnWriteArrayList<String>()

    val base: String get() = "http://127.0.0.1:${server.address.port}"

    init {
        server.createContext("/") { exchange -> exchange.use { answer(it) } }
        server.start()
    }

    fun repo(id: String, files: Map<String, ByteArray>, task: String? = "text-classification") {
        repos[id.lowercase()] = Repo(id, files, task)
    }

    private fun answer(exchange: HttpExchange) {
        val path = URLDecoder.decode(exchange.requestURI.rawPath, Charsets.UTF_8).removePrefix("/")
        when {
            path.startsWith("api/models/") && "/tree/" in path -> {
                val repo = find(path.removePrefix("api/models/").substringBefore("/tree/")) ?: return missing(exchange)
                send(exchange, 200, tree(repo).toByteArray(), "application/json")
            }
            path.startsWith("api/models/") -> {
                val repo = find(path.removePrefix("api/models/").substringBefore("/revision/")) ?: return missing(exchange)
                send(exchange, 200, info(repo).toByteArray(), "application/json")
            }
            "/resolve/" in path -> {
                val repo = find(path.substringBefore("/resolve/")) ?: return missing(exchange)
                val file = path.substringAfter("/resolve/").substringAfter('/')
                val bytes = repo.files[file] ?: return missing(exchange)
                downloaded += file
                val range = exchange.requestHeaders.getFirst("Range")?.removePrefix("bytes=")
                val from = range?.substringBefore('-')?.toIntOrNull()
                val end = range?.substringAfter('-')?.toIntOrNull()?.let { minOf(it + 1, bytes.size) } ?: bytes.size
                if (from == null) send(exchange, 200, bytes, "application/octet-stream")
                else if (from >= bytes.size) send(exchange, 416, ByteArray(0), "text/plain")
                else send(exchange, 206, bytes.copyOfRange(from, end), "application/octet-stream")
            }
            else -> missing(exchange)
        }
    }

    private fun find(id: String) = repos[id.lowercase()]

    private fun missing(exchange: HttpExchange) = send(exchange, 404, """{"error":"Repository not found"}""".toByteArray(), "application/json")

    private fun send(exchange: HttpExchange, status: Int, body: ByteArray, type: String) {
        exchange.responseHeaders.add("Content-Type", type)
        exchange.sendResponseHeaders(status, if (body.isEmpty()) -1 else body.size.toLong())
        if (body.isNotEmpty()) exchange.responseBody.use { it.write(body) }
    }

    private fun info(repo: Repo): String =
        """{"id":"${repo.id}","modelId":"${repo.id}","sha":"$SHA","private":false,"gated":false,""" +
            (repo.task?.let { """"pipeline_tag":"$it",""" } ?: "") +
            """"siblings":[${repo.files.keys.joinToString(",") { """{"rfilename":"$it"}""" }}]}"""

    private fun tree(repo: Repo): String = "[" + repo.files.entries.joinToString(",") { (path, bytes) ->
        val lfs = if (path.substringAfterLast('.') in LFS) ""","lfs":{"oid":"${hex("SHA-256", bytes)}","size":${bytes.size},"pointerSize":134}""" else ""
        """{"type":"file","path":"$path","size":${bytes.size},"oid":"${blobId(bytes)}"$lfs}"""
    } + "]"

    private fun blobId(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-1").apply { update("blob ${bytes.size}\u0000".toByteArray(Charsets.US_ASCII)); update(bytes) }.digest().hex()

    private fun hex(algorithm: String, bytes: ByteArray) = MessageDigest.getInstance(algorithm).digest(bytes).hex()

    private fun ByteArray.hex() = joinToString("") { "%02x".format(it) }

    override fun close() = server.stop(0)

    companion object {
        const val SHA = "0123456789abcdef0123456789abcdef01234567"
        private val LFS = setOf("onnx", "safetensors", "bin", "gguf", "h5", "pt", "data")
    }
}
