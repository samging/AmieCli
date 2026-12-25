/*
 * amie: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright (C) 2026 the amie authors
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
 * later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
 * warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
 * details. You should have received a copy of the GNU General Public License along with this program. If not, see
 * <https://www.gnu.org/licenses/>.
 */
package org.amie.cli

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.components.terminal.window.controller.runtime.Served
import java.io.File

/** `amie served`: what answers now in every amie process of this AMP folder, the models, the adapters and the graphs */
object ServedCommand : Command("served", "What answers now, in every amie process that uses this AMP folder: the models served, the adapters and the graphs shown, each with its URL") {
    override val actions = listOf(
        "served" to "every address answering now: a model (model serve, or serve() in a script), an adapter with the model behind it, a graph (onnx view), and the process each is in; the saved adapters that aren't running too",
        "served graph <name> [--port 8080] [--no-open]" to "shows the ONNX graph of the model behind that name; for a graph shown already, opens its page again",
        "served stop <name>" to "stops it, in whichever process it is; a process that was only serving it ends. adapter:<name>, model:<name> or <pid>:<name> when several have the name; all stops everything",
    )
    override val usage = "amie served [action] [args]"
    override val defaultAction = "list"
    override val valued = setOf("--port")
    override val switches = setOf("--no-open")

    /** Something of the list: [pid] is its process, null when it answers but doesn't say which, or doesn't answer ([running] false) */
    data class Found(val entry: Served.Entry, val pid: Long?, val label: String, val running: Boolean = true)

    /** Everything answering now and, last, the saved adapters that aren't */
    fun all(): List<Found> {
        val told = LiveSessions.served().flatMap { p -> p.entries.map { Found(it, p.pid, p.label) } }.sortedBy { KINDS.indexOf(it.entry.kind) }
        val listed = told.filter { it.entry.kind == Served.ADAPTER }.map { it.entry.name }
        // An adapter of a process that can't be asked still answers at its address
        val saved = Adapters.saved().filter { it.name !in listed }.map { a ->
            val now = AdapterCommand.status(a)
            Found(now ?: Served.Entry(Served.ADAPTER, a.name, a.model, a.url, locked = a.apiKey != null), null, "", running = now != null)
        }
        return told + saved
    }

    override fun perform(action: String, flags: Flags, options: Options): Int? = when (action) {
        "list" -> Amie.EXIT_OK.also { lines(all()).forEach(::println) }
        "stop" -> stop(flags.requireWord(0, "the name of what to stop, or all") ?: return Amie.EXIT_USAGE)
        "graph" -> graph(flags.requireWord(0, "the name of a served model or an adapter") ?: return Amie.EXIT_USAGE, flags)
        else -> null
    }

    internal fun lines(found: List<Found>): List<String> {
        if (found.isEmpty()) return listOf("Nothing answers now. amie model serve <name>, amie adapter serve <name> <model> and amie onnx view <model> start something")
        val rows = found.map { f ->
            val e = f.entry
            listOf(
                e.kind, e.name,
                if (e.kind == Served.GRAPH) shortened(File(e.model)) else e.model + if (e.kept.isEmpty()) "" else " (${e.kept.joinToString()} kept)",
                e.takes.joinToString(), if (e.kind == Served.GRAPH || !f.running) "" else "${e.requests}" + if (e.errors > 0) ", ${e.errors} failed" else "",
                if (!f.running) "not running" else f.pid?.let { "${f.label.ifEmpty { "amie" }}, pid $it" } ?: "answering",
                e.url + if (e.locked) "  (needs its key)" else "",
            )
        }
        val table = listOf(listOf("KIND", "NAME", "MODEL", "TAKES", "REQUESTS", "IN", "URL")) + rows
        val widths = table.first().indices.map { c -> table.maxOf { it[c].length } }
        val drawn = table.map { row -> row.mapIndexed { c, cell -> if (c == row.lastIndex) cell else cell.padEnd(widths[c]) }.joinToString("  ").trimEnd() }
        return listOf(Style.dim(drawn.first())) + drawn.drop(1) + found.mapNotNull { f -> f.entry.note?.let { "${f.entry.name}: ${f.entry.model} $it" } }
    }

    /** A file as the list has it: from the models' folder when it is in there */
    private fun shortened(file: File): String = file.relativeToOrNull(ModelFolders.amp.root)?.path?.takeIf { !it.startsWith("..") } ?: file.shown

    /** Those [what] names: `app`, `adapter:app`, or either after `<pid>:` */
    internal fun named(what: String, among: List<Found>): List<Found> {
        fun match(f: Found, name: String) = f.entry.name == name || f.entry.key == name
        return among.filter { match(it, what) }.ifEmpty {
            val pid = what.substringBefore(':', "").toLongOrNull() ?: return emptyList()
            among.filter { it.pid == pid && match(it, what.substringAfter(':')) }
        }
    }

    private fun stop(what: String): Int {
        val running = all().filter { it.running }
        val chosen = if (what == "all") running else named(what, running)
        if (chosen.isEmpty()) return if (what == "all") Amie.EXIT_OK.also { println("Nothing answers now") } else fail("Nothing called '$what' answers now; amie served lists what does")
        if (what != "all" && chosen.size > 1) return fail("'$what' is several, say which: " + chosen.joinToString(", ") { if (chosen.count { o -> o.entry.key == it.entry.key } > 1) "${it.pid}:${it.entry.key}" else it.entry.key })
        // Each is tried, whatever came of the one before
        val left = chosen.map { f ->
            val closed = f.pid?.let { LiveSessions.unserve(it, f.entry.key) }
            when {
                f.pid == null -> fail("${f.entry.name} answers at ${f.entry.url} in a process that can't be asked to stop it: end that process")
                closed == null -> fail("Process ${f.pid} didn't answer, so ${f.entry.name} may go on")
                closed == 0 -> Amie.EXIT_OK.also { println("${f.entry.name} was stopped already") }
                else -> Amie.EXIT_OK.also { println("Stopped the ${f.entry.kind} ${f.entry.name}, ${f.entry.url}") }
            }
        }
        return left.max()
    }

    private fun graph(what: String, flags: Flags): Int {
        val found = named(what, all())
        found.firstOrNull { it.entry.kind == Served.GRAPH }?.let {
            println("${it.entry.name} is at ${it.entry.url}")
            if (!flags.has("--no-open")) LearnBook.openInBrowser(it.entry.url)
            return Amie.EXIT_OK
        }
        val models = found.map { it.entry.model }.distinct()
        if (models.isEmpty()) return fail("Nothing called '$what' is served; amie served lists what is, and amie onnx view shows any model's graph")
        if (models.size > 1) return fail("'$what' is several, say which: ${found.joinToString(", ") { it.entry.key }}")
        return OnnxCommand.view(models.single(), flags)
    }

    private val KINDS = listOf(Served.MODEL, Served.ADAPTER, Served.GRAPH)
}
