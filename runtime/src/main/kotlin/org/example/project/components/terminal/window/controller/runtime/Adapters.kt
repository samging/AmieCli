package org.example.project.components.terminal.window.controller.runtime

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.URI
import java.security.MessageDigest
import java.time.Instant
import java.util.Base64
import java.util.concurrent.CancellationException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.Semaphore
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initMod.InitMod
import org.example.project.components.terminal.initModOptim.InitModOptim
import org.example.project.components.terminal.initModOptim.Optimized
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.integrations.amiePilot.AmiePilotOpeners
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modules.hasModule
import org.example.project.util.Secrets

/** An adapter as it is kept in AMP/adapters/<name>.json, so it starts again where it was, with the model it had */
@Serializable
data class AdapterSettings(
    val name: String,
    val model: String,
    /** The model on ExecuTorch when it can be, as initModOptim opens it */
    val optim: Boolean = false,
    val host: String = "127.0.0.1",
    val port: Int = 8770,
    /** Where it answers; /adapters/<name> when blank. The path of a serve() keeps an application's URL as it was */
    val path: String = "",
    /** The application's names for text, image, audio and inputs */
    val fields: Map<String, String> = emptyMap(),
    /** What a request sends as "Authorization: Bearer <key>"; `$ENV:NAME` reads it from the environment. Needed to answer other machines */
    val apiKey: String? = null,
) {
    val base: String get() = path.ifBlank { "/adapters/$name" }.let { if (it.startsWith("/")) it else "/$it" }.trimEnd('/').removeSuffix("/predict")
    val url: String get() = "http://$host:$port$base/predict"
    internal val loopback: Boolean get() = InetAddress.getByName(host).isLoopbackAddress

    internal fun checked(): AdapterSettings = apply {
        require(NAME.matches(name)) { "an adapter's name is letters, digits, - and _, not '$name'" }
        require(port in 0..65535) { "a port is from 1 to 65535, not $port" }
        require(base.length > 1) { "an adapter needs a path under its address" }
        fields.values.firstOrNull { v -> Takes.entries.none { it.word == v } }?.let { throw IllegalArgumentException("a field stands for ${Takes.entries.joinToString { it.word }}, not '$it'") }
        require(loopback || !Secrets.resolve(apiKey.orEmpty()).isBlank()) { "answering other machines ($host) needs a key: anyone there could ask the model and change it" }
    }
}

private val NAME = Regex("[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

/**
 * One local address in front of whichever model answers now. An application sends what it has, a text, an image, a
 * sound, tensors; [ModelAdapter] gives the model what it takes, encoded as that model wants it, and answers in one form.
 *
 * [use] puts another model behind the address while it answers: the new one is opened beside the old, and takes
 * the requests from then on; those running end on the old one, which is closed after the last. No request waits and none
 * is refused. When the new model doesn't open, the old one goes on.
 */
class Adapter internal constructor(settings: AdapterSettings, private val open: (String, Boolean) -> Opened) : AutoCloseable {
    /** A model and whether the adapter closes it: one a script or a session holds stays theirs. [note] is why it isn't on ExecuTorch when that was asked */
    internal class Opened(val model: InteractionModel, val own: Boolean, val note: String? = null)

    /** A model in the adapter's pool, counted by the requests on it */
    private class Held(val name: String, val optim: Boolean, val opened: Opened) {
        private var users = 0
        private var retired = false
        val takes: List<Takes> by lazy { ModelAdapter.takes(opened.model) }
        val key: String get() = keyOf(name, optim)

        @Synchronized fun take(): Boolean = if (retired) false else true.also { users++ }
        fun release() { if (synchronized(this) { users--; retired && users == 0 }) end() }
        fun retire() { if (synchronized(this) { val first = !retired; retired = true; first && users == 0 }) end() }
        private fun end() { if (opened.own) runCatching { opened.model.close() }.onFailure { logInternal("adapter: '$name' could not be closed: ${it.message}", LogLevel.ERROR) } }
    }

    @Volatile var settings: AdapterSettings = settings
        internal set
    private val pool = LinkedHashMap<String, Held>()
    @Volatile private var active: Held = held(settings.model, settings.optim)
    @Volatile private var closed = false
    private val switchCount = AtomicInteger()
    private val requestCount = AtomicInteger()
    val startedAt: Instant = Instant.now()

    val name: String get() = settings.name

    /** Where the application sends its requests, whatever the model */
    val url: String get() = settings.url

    /** The model answering now */
    val model: String get() = active.name

    /** The models in memory: the one answering, and those kept to go back to */
    val loaded: List<String> get() = synchronized(pool) { pool.values.map { it.name } }

    /** What the model answering now takes: text, image, audio, inputs */
    val takes: List<String> get() = active.takes.map { it.word }
    /** Why the model answering now runs on ONNX Runtime though ExecuTorch was asked for; null when it doesn't */
    val note: String? get() = active.opened.note
    val switches: Int get() = switchCount.get()
    val requests: Int get() = requestCount.get()

    private fun held(name: String, optim: Boolean): Held = Held(name, optim, open(name, optim)).also { synchronized(pool) { pool[it.key] = it } }

    /**
     * The model named [model] answers from now on, on ExecuTorch when [optim] and it can be. One in the pool takes over
     * at once; another is opened first. The name answering now is opened afresh, which reads its files again. [keep]
     * leaves the model before in memory, so going back to it takes no time. [fields] are the application's names from then on
     */
    @Synchronized
    fun use(model: String, optim: Boolean = false, keep: Boolean = false, fields: Map<String, String>? = null): Adapter {
        check(!closed) { "adapter '$name' is closed" }
        val asked = settings.copy(model = model, optim = optim, fields = fields ?: settings.fields).checked()
        val ready = synchronized(pool) { pool[keyOf(model, optim)] }?.takeIf { it !== active }
        val next = ready ?: Held(model, optim, open(model, optim))
        // Some models are open once however often they are asked for: that one answers already
        if (next.opened.model !== active.opened.model) put(next, keep)
        settings = asked
        Adapters.save(settings)
        return this
    }

    /** The application's names for text, image, audio and inputs, from the next request on; the model stays as it is */
    @Synchronized
    fun name(fields: Map<String, String>): Adapter {
        check(!closed) { "adapter '$name' is closed" }
        settings = settings.copy(fields = fields).checked()
        Adapters.save(settings)
        return this
    }

    /** The same with a model that is open already. It stays its owner's: the adapter doesn't close it, nor start with it again */
    @Synchronized
    fun use(model: InteractionModel, name: String = "script", keep: Boolean = false): Adapter {
        check(!closed) { "adapter '${this.name}' is closed" }
        put(Held(name, false, Opened(model, own = false)), keep)
        return this
    }

    private fun put(next: Held, keep: Boolean) {
        val before = active
        val gone = synchronized(pool) {
            val same = pool.put(next.key, next)
            if (!keep || before.key == next.key) pool.remove(before.key, before)
            listOfNotNull(same.takeIf { it !== next }, before.takeIf { pool[it.key] !== it }).distinct()
        }
        // In place first, retired after: whoever finds the old one retired finds the new one here
        active = next
        gone.forEach { it.retire() }
        switchCount.incrementAndGet()
        logInternal("adapter '$name': '${next.name}' answers now, before it '${before.name}'${if (keep) ", kept in memory" else ""}")
    }

    /** Lets go of a model kept in memory; the one answering stays */
    @Synchronized
    fun release(model: String): Boolean {
        val gone = synchronized(pool) { pool.values.filter { it.name == model && it !== active }.onEach { pool.remove(it.key) } }
        gone.forEach { it.retire() }
        return gone.isNotEmpty()
    }

    internal fun ask(request: AdapterRequest): Pair<String, AdapterReply> {
        requestCount.incrementAndGet()
        while (true) {
            check(!closed) { "adapter '$name' is closed" }
            val held = active
            if (!held.take()) continue
            try {
                return held.name to ModelAdapter.ask(held.name, held.opened.model, request)
            } finally {
                held.release()
            }
        }
    }

    /** Stops answering, and closes its models once the requests on them are done */
    override fun close() {
        synchronized(this) {
            if (closed) return
            closed = true
        }
        Adapters.closed(this)
        synchronized(pool) { pool.values.toList().also { pool.clear() } }.forEach { it.retire() }
    }

    override fun toString(): String = "adapter $name · $model · $url"

    private companion object { fun keyOf(name: String, optim: Boolean) = if (optim) "$name (optim)" else name }
}

/**
 * The adapters open here and the addresses they answer at:
 *
 *  - `POST <base>/predict` asks the model: {"text"}, {"image": base64}, {"audio": base64}, {"inputs"}, or a file's bytes
 *  - `GET <base>` says which model answers, what it takes and which are in memory
 *  - `PUT <base>/model` {"model": "name", "optim": false, "keep": false, "fields": {"review": "text"}} changes the model, by
 *    its name in AMP only, the application's names, or both. It is answered while every model thread is busy
 *
 * They answer this machine only unless a host and a key say otherwise. A page of another site can't use them: its origin is
 * refused, and so is a name of its own pointed at this machine.
 */
object Adapters {
    private val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true; explicitNulls = false }
    private val open = ConcurrentHashMap<String, Adapter>()
    private val servers = HashMap<String, HttpServer>()
    private val threads = AtomicInteger()
    // More threads than [ASKED_AT_ONCE]: how an adapter is and a change of its model don't wait for long answers
    private val executor by lazy {
        ThreadPoolExecutor(64, 64, 30, TimeUnit.SECONDS, LinkedBlockingQueue()) { Thread(it, "amie-adapter-${threads.incrementAndGet()}").apply { isDaemon = true } }.apply { allowCoreThreadTimeOut(true) }
    }
    private val asking = Semaphore(ASKED_AT_ONCE, true)

    val all: List<Adapter> get() = open.values.sortedBy { it.name }
    val anyListening: Boolean get() = open.isNotEmpty()

    operator fun get(name: String): Adapter? = open[name]

    /** Starts [settings]' adapter; one of that name already open here changes to the model instead, and keeps its address */
    fun open(settings: AdapterSettings): Adapter = open(settings, ::openModel)

    @Synchronized
    internal fun open(settings: AdapterSettings, opener: (String, Boolean) -> Adapter.Opened): Adapter {
        settings.checked()
        open[settings.name]?.let { return it.use(settings.model, settings.optim, fields = settings.fields) }
        val address = "${settings.host}:${settings.port}"
        // The port before the model, which can take a while to open
        val server = servers[address] ?: try {
            HttpServer.create(InetSocketAddress(settings.host, settings.port), 0).also { it.executor = executor }
        } catch (e: java.io.IOException) {
            throw IllegalStateException("adapter '${settings.name}' can't answer at $address: ${e.message}. Another port: port = ${settings.port + 1}")
        }
        val fresh = servers[address] == null
        val bound = settings.copy(port = server.address.port)
        var adapter: Adapter? = null
        try {
            adapter = Adapter(bound, opener)
            server.createContext(bound.base) { handle(adapter, it) }
        } catch (e: Exception) {
            adapter?.close()
            if (fresh) server.stop(0)
            throw if (e is IllegalArgumentException && adapter != null) IllegalStateException("${bound.base} is taken at $address") else e
        }
        if (fresh) server.start()
        servers["${bound.host}:${bound.port}"] = server
        open[bound.name] = adapter
        save(bound)
        logInternal("adapter '${bound.name}': '${bound.model}' answers at ${bound.url}")
        return adapter
    }

    @Synchronized
    internal fun closed(adapter: Adapter) {
        if (!open.remove(adapter.name, adapter)) return
        val key = "${adapter.settings.host}:${adapter.settings.port}"
        val server = servers[key] ?: return
        runCatching { server.removeContext(adapter.settings.base) }
        if (open.values.none { "${it.settings.host}:${it.settings.port}" == key }) {
            servers.remove(key)
            // The requests running get their answer
            Thread({ server.stop(10) }, "amie-adapter-stop").apply { isDaemon = true }.start()
        }
        logInternal("adapter '${adapter.name}': closed after ${adapter.requests} requests")
    }

    fun closeAll() = all.forEach { it.close() }

    // ---- What is kept

    /** Where the settings are; tests give their own */
    internal var folder: () -> File = { File(ModelFolders.amp.amp, "adapters") }

    fun saved(): List<AdapterSettings> = folder().listFiles { f -> f.extension == "json" }.orEmpty().sorted().mapNotNull { f -> runCatching { json.decodeFromString<AdapterSettings>(f.readText()) }.getOrNull() }

    fun saved(name: String): AdapterSettings? = saved().firstOrNull { it.name == name }

    fun save(settings: AdapterSettings) {
        val file = File(folder().apply { mkdirs() }, "${settings.checked().name}.json")
        val next = File(file.path + ".new")
        next.writeText(json.encodeToString(settings))
        java.nio.file.Files.move(next.toPath(), file.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING)
    }

    fun forget(name: String): Boolean = saved(name) != null && File(folder(), "$name.json").delete()

    // ---- Opening a model

    /** [name] as initMod or initModOptim opens it, checked as they check it, and held by no script */
    private fun openModel(name: String, optim: Boolean): Adapter.Opened {
        val say: (String) -> Unit = { logInternal(it) }
        var note: String? = null
        if (optim) {
            when (val made = InitModOptim.open(name, OptimOptions(), say)) {
                is Optimized.OnExecuTorch -> return Adapter.Opened(made.model, own = made.model.handedOut())
                is Optimized.TextOnExecuTorch -> return Adapter.Opened(made.session, own = made.new)
                is Optimized.OnOnnxRuntime -> note = "runs on ONNX Runtime, not ExecuTorch: ${made.reasons.joinToString("; ")}".also { logInternal("adapter: '$name' $it") }
            }
        }
        val target = ModelChecks.targetOf(name) ?: throw IllegalArgumentException("'$name' is a package: an adapter takes a model")
        ModelChecks.refuseIfFailed(target)
        val opened = when {
            hasModule(name) -> Adapter.Opened(InitMod(name, AmiePilotOpeners.all).create(), own = true)
            !TextModels.has(name) && ImportedModels.has(name) -> Adapter.Opened(ImportedModels.open(name = name), own = true)
            !TextModels.has(name) && ImportedModels.looksLikePath(name) -> Adapter.Opened(ImportedModels.open(path = ImportedModels.expand(name)), own = true)
            else -> ModelSessions.acquire(name).let { (session, new) -> Adapter.Opened(session, own = new) }
        }
        return Adapter.Opened(ModelChecks.checked(ModelChecks.targetOf(name) ?: target, opened.model, say), opened.own, note)
    }

    // ---- HTTP

    private fun handle(adapter: Adapter, exchange: HttpExchange) = exchange.use {
        val begun = System.nanoTime()
        val (status, reply) = try {
            guard(adapter.settings, it) ?: route(adapter, it, begun)
        } catch (e: BadRequest) {
            e.status to error(e.message!!)
        } catch (e: CancellationException) {
            503 to error("'${adapter.model}' was closed elsewhere: PUT ${adapter.settings.base}/model opens it again")
        } catch (e: Exception) {
            logInternal("adapter '${adapter.name}': ${e.message}", LogLevel.ERROR)
            500 to error(e.message ?: e.javaClass.simpleName)
        }
        val bytes = if (reply == null) null else reply.toString().toByteArray()
        if (bytes != null) it.responseHeaders.set("Content-Type", "application/json; charset=utf-8")
        it.responseHeaders.set("X-Content-Type-Options", "nosniff")
        it.sendResponseHeaders(status, if (bytes == null) -1 else bytes.size.toLong())
        if (bytes != null) it.responseBody.write(bytes)
        // What came of it, never what was sent
        logInternal("adapter '${adapter.name}': ${it.requestMethod} ${it.requestURI.path} $status in ${(System.nanoTime() - begun) / 1_000_000} ms")
    }

    // Who may ask: null lets it go on
    private fun guard(settings: AdapterSettings, exchange: HttpExchange): Pair<Int, JsonObject?>? {
        val headers = exchange.requestHeaders
        if (settings.loopback && !local(headers.getFirst("Host")?.let { "http://$it" })) return 403 to error("this adapter answers at ${settings.url}")
        headers.getFirst("Origin")?.let { origin ->
            // A page of this machine, a front end being written, may ask; one from elsewhere may not
            if (!local(origin)) return 403 to error("a page of $origin may not ask this adapter")
            exchange.responseHeaders.set("Access-Control-Allow-Origin", origin)
            exchange.responseHeaders.set("Vary", "Origin")
            if (exchange.requestMethod == "OPTIONS") {
                exchange.responseHeaders.set("Access-Control-Allow-Methods", "GET, POST, PUT")
                exchange.responseHeaders.set("Access-Control-Allow-Headers", "Content-Type, Authorization")
                return 204 to null
            }
        }
        val key = settings.apiKey?.let(Secrets::resolve) ?: return null
        val sent = headers.getFirst("Authorization").orEmpty().removePrefix("Bearer ").trim()
        if (key.isNotBlank() && MessageDigest.isEqual(key.toByteArray(), sent.toByteArray())) return null
        exchange.responseHeaders.set("WWW-Authenticate", "Bearer realm=\"amie\"")
        return 401 to error("send the key as the header Authorization: Bearer <key>")
    }

    private fun local(address: String?): Boolean = runCatching { URI(address!!).host.removeSurrounding("[", "]") }.getOrNull() in setOf("localhost", "127.0.0.1", "::1")

    private fun route(adapter: Adapter, exchange: HttpExchange, begun: Long): Pair<Int, JsonObject> {
        val rest = exchange.requestURI.path.removePrefix(adapter.settings.base).trimEnd('/')
        val method = exchange.requestMethod
        fun only(vararg allowed: String) { if (method !in allowed) throw BadRequest(405, "$method isn't answered here, ${allowed.joinToString(" or ")} is") }
        return when (rest) {
            "" -> { only("GET"); 200 to status(adapter) }
            "/predict" -> {
                only("POST")
                val request = AdapterRequest.parse(exchange.requestHeaders.getFirst("Content-Type"), body(exchange), adapter.settings.fields)
                asking.acquire()
                val (model, reply) = try { adapter.ask(request) } finally { asking.release() }
                200 to buildJsonObject {
                    put("adapter", adapter.name)
                    put("model", model)
                    put("answer", reply.answer?.let(::JsonPrimitive) ?: JsonNull)
                    put("predictions", JsonArray(reply.predictions.map { p -> buildJsonObject { put("label", p.label); put("score", p.score) } }))
                    put("outputs", JsonObject(reply.outputs.mapValues { ModelAdapter.json(it.value) }))
                    reply.audio?.let { put("audio", Base64.getEncoder().encodeToString(it)) }
                    put("ms", (System.nanoTime() - begun) / 1_000_000)
                }
            }
            "/model" -> {
                only("PUT", "GET")
                if (method == "GET") return 200 to status(adapter)
                val asked = runCatching { Json.parseToJsonElement(body(exchange).decodeToString()) as JsonObject }.getOrNull()
                val model = (asked?.get("model") as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
                val fields = when (val sent = asked?.get("fields")) {
                    null -> null
                    is JsonObject -> sent.mapValues { (it.value as? JsonPrimitive)?.content.orEmpty() }
                    else -> throw BadRequest(400, "fields are {\"yours\": \"text\"}")
                }
                val before = adapter.model
                fun changed() = 200 to JsonObject(status(adapter) + mapOf("before" to JsonPrimitive(before), "ms" to JsonPrimitive((System.nanoTime() - begun) / 1_000_000)))
                if (model.isEmpty()) {
                    if (fields == null) throw BadRequest(400, "send {\"model\": \"name\"}")
                    try { adapter.name(fields) } catch (e: IllegalArgumentException) { throw BadRequest(400, e.message!!) }
                    return changed()
                }
                // A name AMP knows: a path would open any file of this machine for whoever can ask
                if (ImportedModels.looksLikePath(model) || model.endsWith(".jar", ignoreCase = true)) throw BadRequest(400, "a model by its name in AMP, not a path")
                fun flag(key: String) = (asked?.get(key) as? JsonPrimitive)?.booleanOrNull ?: false
                try {
                    adapter.use(model, flag("optim"), flag("keep"), fields)
                } catch (e: Exception) {
                    throw BadRequest(409, "'$model' didn't open, '$before' goes on answering: ${e.message}")
                }
                changed()
            }
            else -> throw BadRequest(404, "nothing at $rest; POST ${adapter.settings.base}/predict asks the model")
        }
    }

    private fun status(adapter: Adapter): JsonObject = buildJsonObject {
        put("adapter", adapter.name)
        put("model", adapter.model)
        put("takes", JsonArray(adapter.takes.map(::JsonPrimitive)))
        adapter.note?.let { put("note", it) }
        put("loaded", JsonArray(adapter.loaded.map(::JsonPrimitive)))
        put("url", adapter.url)
        put("fields", JsonObject(adapter.settings.fields.mapValues { JsonPrimitive(it.value) }))
        put("requests", adapter.requests)
        put("switches", adapter.switches)
    }

    private fun body(exchange: HttpExchange): ByteArray = exchange.requestBody.readNBytes(MOST_BYTES + 1).also { if (it.size > MOST_BYTES) throw BadRequest(413, "over ${MOST_BYTES shr 20} MB") }

    private fun error(message: String): JsonObject = buildJsonObject { put("error", message) }

    private const val MOST_BYTES = 64 shl 20
    private const val ASKED_AT_ONCE = 8
}
