package org.vektor.cli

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
import org.example.project.components.terminal.window.controller.runtime.Served
import org.example.project.util.Secrets

/** `vektor adapter`: one local address in front of a model that can be changed while it answers */
object AdapterCommand : Command("adapter", "One URL for any model") {
    override val actions = listOf(
        "adapter serve <name> [model] [--port <n>] [--optim] [--path <p>]" to "http://127.0.0.1:8770/adapters/<name>/predict",
        "adapter serve ... [--field review=text] [--host <h> --key '${'$'}ENV:NAME']" to "names of your request fields; another host needs a key",
        "adapter use <name> [model] [--optim] [--keep] [--field review=text]" to "switches the model, or the names, while it runs",
        "adapter list" to "every adapter and its model",
        "adapter remove <name>" to "forgets one that is not running",
    )
    override val valued = setOf("--port", "--path", "--field", "--host", "--key")
    override val switches = setOf("--optim", "--keep")

    override fun perform(action: String, flags: Flags, options: Options): Int? = when (action) {
        "serve" -> serve(flags)
        "use" -> use(flags)
        "list" -> list()
        "remove" -> {
            val name = flags.requireWord(0, "the adapter's name") ?: return Vektor.EXIT_USAGE
            val saved = Adapters.saved(name)
            when {
                saved == null -> fail("No adapter '$name'; adapter list names them")
                ask(saved, "GET", "") != null -> fail("'$name' is answering at ${saved.url}: stop it first")
                else -> Vektor.EXIT_OK.also { Adapters.forget(name); println("'$name' is forgotten") }
            }
        }
        else -> null
    }

    private fun serve(flags: Flags): Int {
        val name = flags.requireWord(0, "the adapter's name") ?: return Vektor.EXIT_USAGE
        val saved = Adapters.saved(name)
        val model = flags.words.getOrNull(1) ?: saved?.model ?: return failUsage("Which model answers first? vektor adapter serve $name <model>")
        val port = flags.valueOf("--port")?.let { p -> p.toIntOrNull()?.takeIf { it in 1..65535 } ?: return failUsage("--port needs a number from 1 to 65535") }
        val fields = flags.valueOf("--field")?.let { fields(it) ?: return failUsage("--field is yours=text, more of them after commas") }
        if (saved != null && ask(saved, "GET", "")?.first == 200) {
            // It answers already: what can change under its requests does, and its address can't
            val moved = (port != null && port != saved.port) || flags.valueOf("--host").let { it != null && it != saved.host } ||
                flags.valueOf("--path").let { it != null && saved.copy(path = it).base != saved.base } || flags.valueOf("--key").let { it != null && it != saved.apiKey }
            if (moved) return fail("'$name' is answering at ${saved.url}: stop it first to change its port, host, path or key")
            return change(saved, flags.words.getOrNull(1), flags.has("--optim"), keep = false, fields)
        }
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
        println("  change   vektor adapter use $name <model>")
        if (Repl.running) println("  stop     vektor served stop ${Served.ADAPTER}:$name")
        Serving.waitWhileListening("vektor adapter serve $name")
        return Vektor.EXIT_OK
    }

    private fun use(flags: Flags): Int {
        val name = flags.requireWord(0, "the adapter's name") ?: return Vektor.EXIT_USAGE
        val given = flags.words.getOrNull(1)
        val fields = flags.valueOf("--field")?.let { fields(it) ?: return failUsage("--field is yours=text, more of them after commas") }
        if (given == null && fields == null && !Picker.possible) return Vektor.EXIT_USAGE.also { flags.requireWord(1, "the model to change to") }
        val saved = Adapters.saved(name) ?: return fail("No adapter '$name'; vektor adapter serve $name ${given ?: "<model>"} starts one")
        val model = given ?: if (fields != null) null else pickModel(name, status(saved)?.model ?: saved.model) ?: return Vektor.EXIT_OK.also { println("Nothing changed") }
        return change(saved, model, flags.has("--optim"), flags.has("--keep"), fields)
    }

    /** Puts [model] (null: the one it has) and [fields] (null: those it has) behind the adapter as it runs, or for its next start */
    private fun change(saved: AdapterSettings, model: String?, optim: Boolean, keep: Boolean, fields: Map<String, String>?): Int {
        val name = saved.name
        if (model == null && fields == null) return Vektor.EXIT_OK.also { println("'$name' answers already at ${saved.url}") }
        val body = buildJsonObject {
            model?.let { put("model", it); put("optim", optim); put("keep", keep) }
            fields?.let { f -> put("fields", JsonObject(f.mapValues { JsonPrimitive(it.value) })) }
        }
        val (status, reply) = ask(saved, "PUT", "/model", body) ?: run {
            val next = saved.copy(model = model ?: saved.model, optim = if (model == null) saved.optim else optim, fields = fields ?: saved.fields)
            try { Adapters.save(next) } catch (e: IllegalArgumentException) { return failUsage(e.message!!) }
            println("'$name' isn't running; it starts with '${next.model}' the next time: vektor adapter serve $name")
            return Vektor.EXIT_OK
        }
        if (status != 200) return fail(reply.word("error").ifEmpty { "'$name' answered $status" })
        if (model != null) println("'$name' answers with '${reply.word("model")}' now, before it '${reply.word("before")}' (${reply.word("ms")} ms); it takes ${reply.words("takes")}")
        fields?.let { f -> println("'$name' reads ${f.entries.joinToString { "${it.key} as ${it.value}" }}") }
        reply.word("note").ifEmpty { null }?.let { println("  it $it") }
        println("  ${reply.word("url")}")
        return Vektor.EXIT_OK
    }

    private fun list(): Int {
        val rows = Adapters.saved().map { a ->
            val now = ask(a, "GET", "")?.takeIf { it.first == 200 }?.second
            listOf(a.name, now?.word("model") ?: a.model, if (now != null) "answering" else "", now?.words("takes") ?: "", a.url)
        }
        if (rows.isEmpty()) println("No adapters; vektor adapter serve <name> <model> starts one") else printTable(listOf("Name", "Model", "State", "Takes", "URL"), rows)
        return Vektor.EXIT_OK
    }

    /** The model picked for the adapter [name] from those of AMP, [now] the one it has; null when the pick is left */
    private fun pickModel(name: String, now: String): String? {
        val models = ModelsCommand.names()
        val width = models.maxOfOrNull { it.first.length } ?: 0
        return Picker.pick(
            "Which model answers at '$name'? Now it is '$now'", models.mapIndexed { i, (model, kind) -> Picker.Line.Row(i, "${model.padEnd(width)}  $kind") },
            taken = setOfNotNull(models.indexOfFirst { it.first == now }.takeIf { it >= 0 }), several = false, status = { rows -> rows.firstOrNull()?.let { models[it].first }.orEmpty() },
            enter = "puts the one under the cursor behind the adapter",
        )?.firstOrNull()?.let { models[it].first }
    }

    /** What the adapter at [saved]'s address says of itself; null when it doesn't answer */
    internal fun status(saved: AdapterSettings): Served.Entry? = ask(saved, "GET", "")?.takeIf { it.first == 200 }?.second?.let { now ->
        fun list(key: String) = (now[key] as? JsonArray).orEmpty().map { (it as JsonPrimitive).content }
        Served.Entry(
            Served.ADAPTER, saved.name, now.word("model"), saved.url, takes = list("takes"), kept = list("loaded") - now.word("model"), requests = now.word("requests").toIntOrNull() ?: 0,
            switches = now.word("switches").toIntOrNull() ?: 0, note = now.word("note").ifEmpty { null }, locked = saved.apiKey != null,
        )
    }

    private fun JsonObject.word(key: String) = (this[key] as? JsonPrimitive)?.content.orEmpty()
    private fun JsonObject.words(key: String) = (this[key] as? JsonArray).orEmpty().joinToString { (it as JsonPrimitive).content }

    /** What the running adapter answers; null when none of that name does */
    private fun ask(adapter: AdapterSettings, method: String, path: String, body: JsonObject? = null): Pair<Int, JsonObject>? {
        val host = if (adapter.host == "0.0.0.0") "127.0.0.1" else adapter.host
        val request = HttpRequest.newBuilder(URI("http://$host:${adapter.port}${adapter.base}$path"))
            .method(method, body?.let { HttpRequest.BodyPublishers.ofString(it.toString()) } ?: HttpRequest.BodyPublishers.noBody())
            .header("Content-Type", "application/json")
        // What says how it is answers at once; a program that isn't an adapter may hold its port and say nothing
        if (method == "GET") request.timeout(Duration.ofSeconds(5))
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
