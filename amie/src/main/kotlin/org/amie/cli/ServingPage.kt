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

import org.example.project.components.terminal.window.controller.runtime.Served
import org.example.project.components.terminal.window.controller.util.uptime
import java.io.File
import java.time.Duration
import java.time.Instant

/** The interface's page of what answers now: the models served, the adapters and the graphs, from every process of the AMP folder */
object ServingPage {
    const val TITLE = "Serving"

    /** What [Act.Close] closes when it is something served and no session: this, then the entry's key */
    const val CLOSES = "served:"

    fun page(found: List<ServedCommand.Found>) = Page(
        TITLE, found.map(::item),
        empty = "Nothing serving.",
        starts = listOf("vektor adapter serve app model" to "one URL for any model", "vektor model serve model" to "serve a model"),
        count = found.count { it.running }, live = "answering", columns = listOf("Name", "Kind", "Model", "State", "Requests"),
    )

    private fun item(f: ServedCommand.Found): Item {
        val e = f.entry
        val graph = e.kind == Served.GRAPH
        val behind = if (graph) File(e.model).parent.orEmpty() else e.model
        return Item(
            "served:${f.pid}:${e.key}", e.name,
            when { !f.running -> "adapter · $behind · not running"; graph -> "graph"; e.kind == Served.ADAPTER -> "adapter · $behind · ${e.requests} requests"; else -> "model · ${e.requests} requests" },
            cells = listOf(e.kind, if (graph) File(behind).name else behind, if (f.running) "answering" else "not running", if (graph || !f.running) "" else "${e.requests}"),
            mark = if (f.running) Home.ON to Ink.GREEN else Home.OFF to Ink.LINE,
            details = listOfNotNull(
                "URL" to e.url, "Kind" to e.kind, (if (graph) "Folder" else "Model") to behind,
                e.takes.joinToString().takeIf { it.isNotEmpty() }?.let { "Takes" to it }, e.kept.joinToString().takeIf { it.isNotEmpty() }?.let { "Kept" to "$it" },
                "Requests".takeIf { f.running && !graph }?.let { it to "${e.requests}" + if (e.errors > 0) ", ${e.errors} failed" else "" },
                "Changed".takeIf { f.running && e.kind == Served.ADAPTER }?.let { it to "${e.switches} times" },
                e.note?.let { "Note" to "it $it" }, "Key".takeIf { e.locked }?.let { it to "required" },
                runCatching { uptime(Duration.between(Instant.parse(e.since), Instant.now())) }.getOrNull()?.let { "Up for" to it },
                "Process" to if (!f.running) "none" else f.pid?.let { "$it, ${f.label}" } ?: "one that doesn't say which",
            ),
            choices = listOfNotNull(
                if (graph) Choice("Open", HomePages.command("served", "graph", "${f.pid}:${e.key}"), Ink.ACCENT) else Choice("Graph", HomePages.command("onnx", "view", e.model)),
                Choice("Change model", HomePages.command("adapter", "use", e.name), Ink.ACCENT).takeIf { e.kind == Served.ADAPTER },
                Choice("Start", HomePages.command("adapter", "serve", e.name), Ink.ACCENT).takeIf { !f.running },
                f.pid?.let { Choice("Stop", Act.Close(it, CLOSES + e.key, e.name), Ink.RED) },
                Choice("Back", Act.Back),
            ),
        )
    }
}
