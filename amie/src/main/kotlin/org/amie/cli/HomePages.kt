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
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.modules.ModelGroup
import org.example.project.components.terminal.window.controller.modules.ModelGroups
import org.example.project.components.terminal.window.controller.pluginEngine.PackageMetadata
import org.example.project.components.terminal.window.controller.util.MemoryNow
import org.example.project.components.terminal.window.controller.util.SystemStats
import org.example.project.components.terminal.window.controller.util.bytes
import org.example.project.components.terminal.window.controller.util.percent
import org.example.project.components.terminal.window.controller.util.uptime
import java.io.File
import java.time.Duration
import java.time.Instant

/** The interface's pages, read from the AMP folder, this process and the others that answer on it */
object HomePages {
    private val back = Choice("Back", Act.Back)
    private val open = "●" to Ink.GREEN
    private val nothing = "○" to Ink.DIM

    fun sessions(here: LiveSessions.Process, others: List<LiveSessions.Process>): Page {
        val processes = listOf(here to true) + others.map { it to false }
        return Page(
            "Sessions",
            // This process is shown once something is open in it: before that the interface itself is all there is to it
            processes.filter { (p, own) -> !own || p.sessions.isNotEmpty() }.flatMap { (p, own) -> listOf(process(p, own)) + p.sessions.map { session(p, own, it) } },
            empty = "Nothing is open. What a script, a program or the interpreter opens (a model, a group, a package) shows here while it is open, from every process that uses this AMP folder.",
            count = processes.sumOf { it.first.sessions.size },
            live = true,
        )
    }

    private fun process(p: LiveSessions.Process, own: Boolean): Item {
        val n = p.sessions.size
        val name = if (own) "This amie" else p.label.ifEmpty { "a process" }
        return Item(
            "process:${p.pid}", name, "pid ${p.pid} · " + if (n == 0) "nothing open" else "$n open",
            mark = if (n == 0) nothing else open,
            details = listOf("Process" to "${p.pid}", "Runs for" to since(p.startedAt), "Open" to "$n") + listOfNotNull(MemoryNow.footprintOf(p.pid)?.let { "Memory" to bytes(it) }),
            choices = if (n == 0) emptyList() else listOf(Choice(if (n == 1) "Terminate its session" else "Terminate its $n sessions", Act.Close(p.pid.takeIf { !own }, "all", "every session of $name"), Ink.RED), back),
        )
    }

    private fun session(p: LiveSessions.Process, own: Boolean, s: LiveSessions.Row) = Item(
        "session:${p.pid}:${s.key.ifEmpty { "${s.kind}:${s.id}" }}", s.name, "#${s.id} · ${s.kind}" + if (s.running) " · running" else "",
        mark = open, indent = 2,
        details = listOfNotNull(
            "Kind" to s.kind, "State" to if (s.running) "running" else "open, idle", "Open for" to since(s.openedAt),
            s.scope.takeIf { it.isNotEmpty() }?.let { "Held by" to it }, "Session" to "#${s.id}", "Process" to "${p.pid}, " + if (own) "this amie" else p.label,
        ),
        // A process of an earlier amie gives no key: there the id has to do
        choices = listOf(Choice("Terminate", Act.Close(p.pid.takeIf { !own }, s.key.ifEmpty { "#${s.id}" }, s.name), Ink.RED), back),
    )

    fun models(listed: List<ModelsCommand.Listed>) = Page(
        "Models",
        listed.map { m ->
            Item(
                "model:${m.kind}:${m.name}", m.name, listOf(m.kind, m.version, m.origin).filter { it.isNotEmpty() }.joinToString(" · "),
                mark = when (m.check) { "checked" -> "✓" to Ink.GREEN; "failed" -> "✗" to Ink.RED; else -> "·" to Ink.DIM },
                details = listOfNotNull(
                    "Kind" to m.kind, m.version.takeIf { it.isNotEmpty() }?.let { (if (m.kind == "intent") "Version" else "Format") to it }, m.origin.takeIf { it.isNotEmpty() }?.let { "From" to it },
                    "Check" to m.check.ifEmpty { "not checked yet" }, m.labels.takeIf { it.isNotEmpty() }?.let { "Labels" to labelsCell(it) }, "File" to m.file.path,
                ),
                choices = listOfNotNull(
                    Choice("Open in the interpreter", Act.Type("val model = initMod(${m.name.quoted()})"), Ink.ACCENT),
                    Choice("Everything known of it", command("model", "info", m.name)),
                    Choice("Open its graph", command("model", "graph", m.name)).takeIf { OnnxCommand.graphsIn(ModelFolders.amp.modelDir(m.name) ?: m.file).isNotEmpty() },
                    Choice("Its last validation", command("model", "validate", m.name)).takeIf { m.kind == "intent" },
                    Choice("Check that it opens", command("model", "check", m.name)),
                    back,
                ),
            )
        },
        empty = "No models yet. amie hf import owner/name brings one in from Hugging Face, amie model build data.csv trains one.",
        count = listed.size,
    )

    /** The groups of models asked together, and the graphs merged from several: each merge is the group of the models in it */
    fun groups(asked: List<ModelGroup> = ModelGroups.all(), merged: List<MergedGraphs.Merged> = MergedGraphs.all()) = Page(
        "Groups",
        merged.map(::merged) + asked.map { g ->
            Item(
                "group:${g.env}:${g.name}", g.name, "${g.models.size} model${if (g.models.size == 1) "" else "s"} · env ${g.env}", mark = "·" to Ink.DIM,
                details = listOf("Env" to g.env, "Models" to g.models.joinToString(", ").ifEmpty { "none" }),
                choices = listOfNotNull(
                    Choice("Open in the interpreter", Act.Type("val swarm = group(${g.name.quoted()})"), Ink.ACCENT),
                    Choice("Open the graph of one of its models", command("group", "graph", g.name, "--env", g.env)).takeIf { g.models.isNotEmpty() }, back,
                ),
            )
        },
        empty = "No groups. amie group add name model model makes one of models asked together, amie onnx merge a b -o ab.onnx one graph of several.",
        count = asked.size + merged.size,
    )

    private fun merged(m: MergedGraphs.Merged) = Item(
        "merged:${m.file.path}", m.name, "merged graph · ${m.parts.size} models · ${m.how}", mark = "◆" to Ink.PURPLE,
        details = listOf(
            "Models" to m.parts.joinToString(", ") { it.key }, "Joined" to if (m.how == "parallel") "side by side" else "one after another", "Operators" to "${m.nodes}",
            "Ran on" to m.runtime, "Merged" to m.createdAt.take(10), "File" to m.file.path,
        ),
        choices = listOf(
            Choice("Open its graph", command("onnx", "view", m.file.path), Ink.ACCENT),
            Choice("Open in the interpreter", Act.Type("val model = initModOptim(${m.file.path.quoted()})")),
            Choice("Check it against its models", command("group", "check", m.name)),
            Choice("What its record says", command("group", "info", m.name)),
        ) + m.parts.filter { it.file.isFile }.take(MOST_PARTS).map { Choice("Open the graph of ${it.key}", command("onnx", "view", it.file.path)) } + back,
    )

    /** A menu has room for so many of a merge's models */
    private const val MOST_PARTS = 6

    fun packages(): Page {
        val jars = File(AmpFolder.dir, "pluginDir").listFiles { f -> f.isFile && f.extension == "jar" }.orEmpty().sortedBy { it.name }
        return Page(
            "Packages",
            jars.map { jar ->
                val meta = PackageMetadata.read(jar)
                Item(
                    "package:${jar.name}", jar.name, listOfNotNull(meta?.version, bytes(jar.length())).joinToString(" · "), mark = "·" to Ink.DIM,
                    details = listOfNotNull(meta?.name?.let { "Name" to it }, meta?.version?.let { "Version" to it }, meta?.description?.let { "About" to it }, "Size" to bytes(jar.length()), "File" to jar.path),
                    choices = listOf(
                        Choice("Open in the interpreter", Act.Type("val pack = initMod(${jar.name.quoted()})"), Ink.ACCENT),
                        Choice("Everything known of it", command("package", "info", jar.name)),
                        Choice("Its config", command("package", "config", jar.name)),
                        back,
                    ),
                )
            },
            empty = "No package jars. amie package search lists those there are, amie package add x.jar brings one in.",
            count = jars.size,
        )
    }

    fun resources(stats: SystemStats, here: LiveSessions.Process, others: List<LiveSessions.Process>): Page {
        val taken = stats.physicalBytes - SystemStats.availableBytes(stats)
        fun share(part: Long) = if (stats.physicalBytes <= 0) 0.0 else part.toDouble() / stats.physicalBytes
        val now = MemoryNow.read()
        // The footprint, as a model's memory is measured: a model could else show more than the process it is in
        val own = now?.footprintBytes ?: now?.residentBytes ?: stats.residentBytes
        val every = listOf(here) + others
        val loaded = every.flatMap { it.models.orEmpty() }
        val total = loaded.sumOf { it.bytes }
        return Page("Resources", listOf(
            Item("ram", "Machine RAM", "${bytes(taken)} of ${bytes(stats.physicalBytes)}", share = share(taken),
                details = listOf("In use" to bytes(taken), "To be had" to bytes(stats.physicalBytes - taken), "In all" to bytes(stats.physicalBytes))),
            Item("cpu", "Machine CPU", percent(stats.systemCpu), share = stats.systemCpu.coerceAtLeast(0.0),
                details = listOf("Load" to percent(stats.systemCpu), "Cores" to "${stats.processors}")),
            Item("heap", "This amie's heap", "${bytes(stats.heapUsedBytes)} of ${bytes(stats.heapMaxBytes)}", share = stats.heapShare,
                details = listOf("In use" to bytes(stats.heapUsedBytes), "May grow to" to bytes(stats.heapMaxBytes), "Runs for" to uptime(stats.uptime), "Threads" to "${stats.threads}", "CPU" to percent(stats.processCpu))),
            Item("pool", "Model pool", if (loaded.isEmpty()) "no model loaded" else "${about(loaded)} · ${loaded.size} loaded", mark = if (loaded.isEmpty()) nothing else open, share = share(total),
                details = listOfNotNull(
                    "Memory" to "${about(loaded)}, ${percent(share(total))} of the machine's",
                    "Models" to loaded.sortedByDescending { it.bytes }.joinToString(", ") { "${it.name} ${about(listOf(it))}" }.ifEmpty { "none loaded" },
                    "On disk" to bytes(loaded.sumOf { it.fileBytes }),
                    "Runs" to "${loaded.sumOf { it.runs }}, ${loaded.sumOf { it.running }} now",
                    "Processes" to "${every.count { !it.models.isNullOrEmpty() }}",
                    "Holds" to every.flatMap { it.pooled }.joinToString(", ").ifEmpty { "nothing" },
                    every.count { it.models == null }.takeIf { it > 0 }?.let { "Not counted" to "$it of an earlier amie" },
                )),
            Item("own", "This amie", bytes(own), mark = if (here.sessions.isEmpty()) nothing else open, share = share(own),
                details = listOfNotNull("Process" to "${here.pid}", "Resident" to bytes(now?.residentBytes ?: stats.residentBytes), now?.footprintBytes?.let { "Footprint" to bytes(it) }, "Sessions" to "${here.sessions.size}", "Serving" to "${stats.listening}") + models(here)),
        ) + here.models.orEmpty().map { model(here, it, total, ::share) } + others.flatMap { p ->
            val memory = MemoryNow.footprintOf(p.pid)
            val line = process(p, own = false)
            listOf(line.copy(note = memory?.let(::bytes) ?: "", share = memory?.let(::share), details = line.details + models(p))) + p.models.orEmpty().map { model(p, it, total, ::share) }
        })
    }

    /** What [models] took together; "about" when any of it is what files weigh and not a measure */
    private fun about(models: List<LiveSessions.Model>): String = (if (models.all { it.measured }) "" else "~") + bytes(models.sumOf { it.bytes })

    private fun models(p: LiveSessions.Process): List<Pair<String, String>> =
        listOf("Models" to when { p.models == null -> "not said by this earlier amie"; p.models.orEmpty().isEmpty() -> "none loaded"; else -> "${about(p.models.orEmpty())} in ${p.models.orEmpty().size}" })

    private fun model(p: LiveSessions.Process, m: LiveSessions.Model, total: Long, share: (Long) -> Double) = Item(
        "usage:${p.pid}:${m.key}", m.name, "${about(listOf(m))} · ${m.runs} run${if (m.runs == 1) "" else "s"}" + if (m.running > 0) " · running" else "",
        mark = open, indent = 2, share = share(m.bytes),
        details = listOfNotNull(
            "Kind" to m.kind,
            "Memory" to if (m.measured) "${bytes(m.bytes)}, measured as it loaded" else "~${bytes(m.bytes)}, what its files weigh: its load could not be measured",
            "Share" to "${percent(if (total <= 0) 0.0 else m.bytes.toDouble() / total)} of what the models take",
            "On disk" to bytes(m.fileBytes),
            "Runs" to "${m.runs}, ${m.running} now",
            m.runMillis?.let { "Run time" to "$it ms" + if (m.runs > 0) ", %.1f ms a run".format(java.util.Locale.US, it.toDouble() / m.runs) else "" },
            "Used by" to m.usedBy.joinToString(", ").ifEmpty { "nothing in the pool" },
            "Process" to "${p.pid}",
        ),
    )

    fun interpreter() = Page(Home.INTERPRETER, listOf(
        entry("The interpreter", "lines of Kotlin script, kept from one to the next; :ui comes back here", Act.Type(null), ">" to Ink.PURPLE),
        entry("Its commands", ":help", Act.Type(":help")),
        entry("The script's functions", ":api", Act.Type(":api")),
        entry("Recorded runs", ":runs", Act.Type(":runs")),
        entry("Examples", "amie example", Act.Command("example")),
        entry("The command line", "amie --help", Act.Command("--help")),
        entry("The learn book", ":docs", Act.Type(":docs")),
    ))

    private fun entry(name: String, note: String, act: Act, mark: Pair<String, Ink> = "·" to Ink.DIM) =
        Item(name, name, note, mark, details = listOf("Does" to note), choices = listOf(Choice(name, act)))

    /** What stands beside the logo */
    fun about(): List<String> = listOf("amie ${org.example.project.AmieBuild.version} · Kotlin ${Banner.kotlinVersion}", "env ${ScriptEnvironments.current?.name ?: "default"}", AmpFolder.dir.path)

    /** A command line whose words may hold spaces, as [CommandLine.split] reads it back */
    internal fun command(vararg words: String) = Act.Command(words.joinToString(" ") { w -> if (w.all { !it.isWhitespace() && it != '"' && it != '\'' }) w else if ('"' in w) "'$w'" else "\"$w\"" })

    private fun since(at: String): String = runCatching { uptime(Duration.between(Instant.parse(at), Instant.now())) }.getOrDefault("")
}
