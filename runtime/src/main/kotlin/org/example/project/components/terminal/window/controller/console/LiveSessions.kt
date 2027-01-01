package org.example.project.components.terminal.window.controller.console

import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.modules.ModelPool
import org.example.project.components.terminal.window.controller.modules.ModelUsage
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.runtime.Served
import org.example.project.getDirectory
import java.io.File
import java.net.StandardProtocolFamily
import java.net.UnixDomainSocketAddress
import java.nio.ByteBuffer
import java.nio.channels.ServerSocketChannel
import java.nio.channels.SocketChannel
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermissions
import java.security.MessageDigest
import java.time.Instant
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit

/**
 * The sessions of every process that uses Vektor with the same AMP folder, live, for the interpreter to show and stop
 * while those processes keep running. Each such process (a program that uses the library, `vektor run`, the prompt) answers
 * on a Unix domain socket of its own, `<pid>.sock` in [dir], and `vektor session list` asks each one.
 *
 * Two requests, one line each, and nothing else: `list` (the process, its sessions and its models, as JSON) and
 * `terminate <name, #id, key or all>` (how many closed, or why not: a model that is answering stays open). No code runs through it, and the folder is its user's alone (0700).
 * A process that ended leaves no socket behind, and one it left by dying is removed by the next look.
 *
 * Beside those, `served` tells what answers over HTTP there ([Served], which holds no key) and `unserve <key>` stops one of it.
 */
object LiveSessions {
    @Serializable
    data class Row(val id: Int, val name: String, val kind: String, val scope: String = "", val running: Boolean = false, val openedAt: String = "", val key: String = "")

    /** A model loaded there ([ModelUsage]): [bytes] is what it took, [measured] or as its files weigh ([fileBytes]) */
    @Serializable
    data class Model(
        val key: String, val name: String, val kind: String, val bytes: Long = 0, val measured: Boolean = false, val fileBytes: Long = 0,
        val runs: Int = 0, val running: Int = 0, val runMillis: Long? = null, val usedBy: List<String> = emptyList(),
    )

    /** [models] is null from a process of an earlier vektor, which doesn't say; [pooled] is what its session pool holds, by name */
    @Serializable
    data class Process(
        val pid: Long, val label: String, val startedAt: String, val sessions: List<Row>,
        val models: List<Model>? = null, val pooled: List<String> = emptyList(),
    )

    @Serializable
    private data class Closed(val closed: Int, val refused: String? = null)

    /** Longest socket path used: macOS takes 104 bytes, Linux 108 */
    private const val MOST = 100
    private const val ASK_SECONDS = 2L
    private val json = Json { ignoreUnknownKeys = true }
    private val pid = ProcessHandle.current().pid()
    private val startedAt = Instant.now().toString()

    @Volatile private var server: ServerSocketChannel? = null
    @Volatile private var label: String = ""

    /** Whether this process answers: [start] was called and the socket is up */
    val answering: Boolean get() = server?.isOpen == true

    /**
     * Where the sockets of the AMP folder in use are: AMP/live, or, when that path is too long for a socket, a folder
     * under /tmp named after the AMP folder, the same for every process that uses it
     */
    fun dir(amp: File = File(getDirectory().toString())): File {
        val preferred = File(amp, "live")
        val dir = if (File(preferred, "${Long.MAX_VALUE}.sock").path.length <= MOST) preferred
            else File("/tmp", "vektor-${System.getProperty("user.name").orEmpty().take(16)}-${digest(amp.absoluteFile.normalize().path)}")
        if (!dir.isDirectory) {
            dir.mkdirs()
            runCatching { Files.setPosixFilePermissions(dir.toPath(), PosixFilePermissions.fromString("rwx------")) }
        }
        return dir
    }

    /** This process's socket */
    fun socket(): File = File(dir(), "$pid.sock")

    /**
     * Answers on this process's socket from now on, as [what] (`library demo.Main`, `vektor run main.kts`, `vektor prompt`);
     * once per process, a later call only renames it. False when the socket can't be opened, which leaves the process
     * as it was: only the interpreter's view of it is missing then
     */
    @Synchronized
    fun start(what: String): Boolean {
        label = what
        if (answering) return true
        val file = socket()
        return try {
            file.delete()
            val channel = ServerSocketChannel.open(StandardProtocolFamily.UNIX).apply { bind(UnixDomainSocketAddress.of(file.toPath())) }
            server = channel
            Thread({ serve(channel) }, "vektor-live").apply { isDaemon = true }.start()
            Runtime.getRuntime().addShutdownHook(Thread { stop() })
            true
        } catch (e: Exception) {
            logInternal("live sessions: no socket at $file, so the interpreter won't see this process: ${e.message}", LogLevel.ERROR)
            false
        }
    }

    /** Stops answering and removes the socket */
    @Synchronized
    fun stop() {
        val channel = server ?: return
        server = null
        runCatching { channel.close() }
        socket().delete()
    }

    /** This process as [list] shows it */
    fun here(): Process = Process(pid, label, startedAt, HeadlessVektor.listSessions().map { s ->
        Row(s.id, s.owner, s.kind, s.scope.orEmpty(), s.running, s.openedAt.toString(), s.key)
    }, ModelUsage.now().map { m ->
        Model(m.key, m.name, m.kind, m.took?.bytes ?: 0, m.took?.measuredBytes != null, m.took?.fileBytes ?: 0, m.runs, m.running, m.runMillis, m.usedBy)
    }, ModelPool.liveSessions.map { it.label })

    /** Every other process answering for this AMP folder, the oldest first; the sockets of processes that are gone are removed */
    fun others(): List<Process> = sockets().filter { it.first != pid }.mapNotNull { (other, file) ->
        ask(file, "list")?.let { runCatching { json.decodeFromString<Process>(it) }.getOrNull() }
            ?: null.also { if (!ProcessHandle.of(other).map { it.isAlive }.orElse(false)) file.delete() }
    }.sortedBy { it.startedAt }

    /** Closes [what] (a session's name, #id or key, or all) in the process [other]; how many closed, null when it doesn't answer. An IllegalStateException when a model there is answering, which goes on */
    fun terminate(other: Long, what: String): Int? {
        val file = File(dir(), "$other.sock")
        if (!file.exists()) return null
        val answer = ask(file, "terminate ${what.replace("\n", " ")}")?.let { runCatching { json.decodeFromString<Closed>(it) }.getOrNull() } ?: return null
        check(answer.refused == null) { answer.refused!! }
        return answer.closed
    }

    /** What answers in this process, and in every other that says so: one of an earlier vektor doesn't, and is left out */
    fun served(): List<Served.Process> = listOf(servedHere()) + sockets().filter { it.first != pid }.mapNotNull { (_, file) ->
        ask(file, "served")?.let { runCatching { json.decodeFromString<Served.Process>(it) }.getOrNull() }
    }.sortedBy { it.pid }

    private fun servedHere() = Served.Process(pid, label, Served.here())

    /** Stops what [key] names ([Served.Entry.key]) in the process [other]; how many stopped, null when it doesn't answer */
    fun unserve(other: Long, key: String): Int? =
        if (other == pid) Served.stop(key)
        else ask(File(dir(), "$other.sock"), "unserve ${key.replace("\n", " ")}")?.let { runCatching { json.decodeFromString<Closed>(it).closed }.getOrNull() }
            // A process that was up only to serve it may be gone before it has said so
            ?: 1.takeIf { ProcessHandle.of(other).map { p -> runCatching { p.onExit().get(ASK_SECONDS, TimeUnit.SECONDS) }.isSuccess }.orElse(true) }

    private fun sockets(): List<Pair<Long, File>> =
        dir().listFiles { f -> f.name.endsWith(".sock") }.orEmpty().mapNotNull { f -> f.name.removeSuffix(".sock").toLongOrNull()?.let { it to f } }

    /** One request to the socket [file], its one line of answer; null when nothing answers within two seconds */
    internal fun ask(file: File, request: String): String? = runCatching {
        CompletableFuture.supplyAsync {
            SocketChannel.open(UnixDomainSocketAddress.of(file.toPath())).use { channel ->
                channel.write(ByteBuffer.wrap("$request\n".toByteArray()))
                channel.shutdownOutput()
                readLine(channel, limit = 4 shl 20)
            }
        }.get(ASK_SECONDS, TimeUnit.SECONDS)
    }.getOrNull()

    private fun serve(channel: ServerSocketChannel) {
        while (channel.isOpen) {
            val client = try { channel.accept() } catch (_: Exception) { break }
            client.use { c ->
                runCatching {
                    val request = readLine(c, limit = 1024)?.trim().orEmpty()
                    c.write(ByteBuffer.wrap((answer(request) + "\n").toByteArray()))
                }.onFailure { logInternal("live sessions: a request failed: ${it.message}", LogLevel.ERROR) }
            }
        }
    }

    private fun answer(request: String): String = when {
        request == "list" -> json.encodeToString(here())
        request.startsWith("terminate ") -> {
            val what = request.removePrefix("terminate ").trim()
            try {
                val closed = if (what.equals("all", ignoreCase = true)) HeadlessVektor.terminateAll() else HeadlessVektor.terminate(what)
                logInternal("live sessions: the interpreter closed '$what' here ($closed)")
                json.encodeToString(Closed(closed))
            } catch (e: IllegalStateException) {
                logInternal("live sessions: '$what' isn't closed: ${e.message}")
                json.encodeToString(Closed(0, e.message))
            }
        }
        request == "served" -> json.encodeToString(servedHere())
        request.startsWith("unserve ") -> json.encodeToString(Closed(Served.stop(request.removePrefix("unserve ").trim())))
        else -> """{"error":"asks are list, terminate <what>, served and unserve <what>"}"""
    }

    private fun readLine(channel: SocketChannel, limit: Int): String? {
        val out = java.io.ByteArrayOutputStream()
        val buffer = ByteBuffer.allocate(8192)
        while (out.size() < limit) {
            buffer.clear()
            val n = channel.read(buffer)
            if (n < 0) break
            out.write(buffer.array(), 0, n)
            if (buffer.array().take(n).contains('\n'.code.toByte())) break
        }
        return out.toString(Charsets.UTF_8).substringBefore('\n').takeIf { out.size() > 0 }
    }

    private fun digest(text: String): String =
        MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).joinToString("") { "%02x".format(it) }.take(12)
}
