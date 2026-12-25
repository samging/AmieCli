package org.amie.cli

import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.example.project.components.terminal.window.controller.runtime.AdapterSettings
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.util.Secrets

/** `amie adapter`: one local address in front of a model that can be changed while it answers */
object AdapterCommand : Command("adapter", "One local URL for whichever model answers now: the model behind it changes while the application goes on") {
    override val actions = listOf(
        "adapter serve <name> [model] [--port <n>] [--optim] [--path <p>]" to "answers POST at http://127.0.0.1:8770/adapters/<name>/predict until ctrl-c, with the model named, else the one it had. A request is {\"text\"}, {\"image\": base64}, {\"audio\": base64}, {\"inputs\"} or a file's bytes; the model gets what it takes. --optim runs it on ExecuTorch when it can",
        "adapter serve ... [--field review=text] [--host <h> --key '${'$'}ENV:NAME']" to "--field names what the application calls text, image, audio or inputs, more after commas; another host than this machine needs a key, which requests send as Authorization: Bearer <key>",
        "adapter use <name> <model> [--optim] [--keep]" to "puts another model behind the adapter that is running, from any terminal: requests running end on the model before and none is refused. --keep leaves that one in memory, to go back to at once",
        "adapter list" to "the adapters, the model of each, and whether it is answering",
        "adapter remove <name>" to "forgets an adapter that isn't running",
    )
    override val valued = setOf("--port", "--path", "--field", "--host", "--key")
    private val switches = setOf("--optim", "--keep")

    override fun run(args: List<String>, options: Options): Int {
        args.firstOrNull { it.startsWith("--") && '=' !in it && it !in valued && it !in switches && it != "--help" }?.let { return failUsage("Unknown option $it for adapter") }
        return super.run(args, options)
    }

    override fun perform(action: String, flags: Flags, options: Options): Int? = when (action) {
        "serve" -> serve(flags)
        "use" -> use(flags)
        "list" -> list()
        "remove" -> {
            val name = flags.requireWord(0, "the adapter's name") ?: return Amie.EXIT_USAGE
            val saved = Adapters.saved(name)
            when {
                saved == null -> fail("No adapter '$name'; adapter list names them")
                ask(saved, "GET", "") != null -> fail("'$name' is answering at ${saved.url}: stop it first")
                else -> Amie.EXIT_OK.also { Adapters.forget(name); println("'$name' is forgotten") }
            }
        }
        else -> null
    }

    private fun serve(flags: Flags): Int {
        val name = flags.requireWord(0, "the adapter's name") ?: return Amie.EXIT_USAGE
        val saved = Adapters.saved(name)
        val model = flags.words.getOrNull(1) ?: saved?.model ?: return failUsage("Which model answers first? amie adapter serve $name <model>")
        val port = flags.valueOf("--port")?.let { p -> p.toIntOrNull()?.takeIf { it in 1..65535 } ?: return failUsage("--port needs a number from 1 to 65535") }
        val fields = flags.valueOf("--field")?.let { fields(it) ?: return failUsage("--field is yours=text, more of them after commas") }
        val before = saved ?: AdapterSettings(name, model)
        val settings = before.copy(
            model = model, optim = flags.has("--optim") || (saved?.optim == true && model == saved.model), host = flags.valueOf("--host") ?: before.host, port = port ?: before.port,
            path = flags.valueOf("--path") ?: before.path, fields = fields ?: before.fields, apiKey = flags.valueOf("--key") ?: before.apiKey,
        )
        val adapter = try {
            Output.withInternalShown { Adapters.open(settings) }
        } catch (e: Exception) {
            return fail(e.message ?: "'$name' could not start")
        }
        println("'$model' answers POST at ${adapter.url}")
        println("  takes    ${adapter.takes.joinToString()}")
        adapter.note?.let { println("  note     it $it") }
        println("  change   amie adapter use $name <model>")
        Serving.waitWhileListening()
        return Amie.EXIT_OK
    }

    private fun use(flags: Flags): Int {
        val name = flags.requireWord(0, "the adapter's name") ?: return Amie.EXIT_USAGE
        val model = flags.requireWord(1, "the model to change to") ?: return Amie.EXIT_USAGE
        val saved = Adapters.saved(name) ?: return fail("No adapter '$name'; amie adapter serve $name $model starts one")
        val optim = flags.has("--optim")
        val (status, reply) = ask(saved, "PUT", "/model", buildJsonObject { put("model", model); put("optim", optim); put("keep", flags.has("--keep")) }) ?: run {
            Adapters.save(saved.copy(model = model, optim = optim))
            println("'$name' isn't running; it starts with '$model' the next time: amie adapter serve $name")
            return Amie.EXIT_OK
        }
        if (status != 200) return fail(reply.word("error").ifEmpty { "'$name' answered $status" })
        println("'$name' answers with '${reply.word("model")}' now, before it '${reply.word("before")}' (${reply.word("ms")} ms); it takes ${reply.words("takes")}")
        reply.word("note").ifEmpty { null }?.let { println("  it $it") }
        println("  ${reply.word("url")}")
        return Amie.EXIT_OK
    }

    private fun list(): Int {
        val rows = Adapters.saved().map { a ->
            val now = ask(a, "GET", "")?.takeIf { it.first == 200 }?.second
            listOf(a.name, now?.word("model") ?: a.model, if (now != null) "answering" else "", now?.words("takes") ?: "", a.url)
        }
        if (rows.isEmpty()) println("No adapters; amie adapter serve <name> <model> starts one") else printTable(rows)
        return Amie.EXIT_OK
    }

    private fun JsonObject.word(key: String) = (this[key] as? JsonPrimitive)?.content.orEmpty()
    private fun JsonObject.words(key: String) = (this[key] as? JsonArray).orEmpty().joinToString { (it as JsonPrimitive).content }

    /** What the running adapter answers; null when none of that name does */
    private fun ask(adapter: AdapterSettings, method: String, path: String, body: JsonObject? = null): Pair<Int, JsonObject>? {
        val host = if (adapter.host == "0.0.0.0") "127.0.0.1" else adapter.host
        val request = HttpRequest.newBuilder(URI("http://$host:${adapter.port}${adapter.base}$path"))
            .method(method, body?.let { HttpRequest.BodyPublishers.ofString(it.toString()) } ?: HttpRequest.BodyPublishers.noBody())
            .header("Content-Type", "application/json")
        adapter.apiKey?.let(Secrets::resolve)?.takeIf { it.isNotBlank() }?.let { request.header("Authorization", "Bearer $it") }
        return try {
            // A model can take minutes to open; the connection itself is there at once or not at all
            val answer = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build().send(request.build(), HttpResponse.BodyHandlers.ofString())
            val reply = runCatching { Json.parseToJsonElement(answer.body()) as JsonObject }.getOrNull() ?: return null
            // Something else may answer at that port
            if (answer.statusCode() == 200 && reply.word("adapter") != adapter.name) null else answer.statusCode() to reply
        } catch (e: IOException) {
            null
        }
    }

    /** `a=text,b=image` as a map; null when it isn't that */
    internal fun fields(text: String): Map<String, String>? = text.split(',').filter { it.isNotBlank() }.associate { pair ->
        val (theirs, ours) = pair.split('=').map { it.trim() }.takeIf { it.size == 2 && it.none(String::isEmpty) } ?: return null
        theirs to ours
    }
}
