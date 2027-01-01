/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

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
    private val open = Home.ON to Ink.GREEN
    private val nothing = Home.OFF to Ink.LINE

    fun sessions(here: LiveSessions.Process, others: List<LiveSessions.Process>): Page {
        val processes = listOf(here to true) + others.map { it to false }
        return Page(
            "Sessions",
            // A process with nothing open is on the Resources page only
            processes.filter { (p, _) -> p.sessions.isNotEmpty() }.flatMap { (p, own) -> listOf(process(p, own)) + p.sessions.map { session(p, own, it) } },
            empty = "Nothing open.",
            starts = listOf("val model = initModel(\"name\")" to "open a model", "vektor run main.kts" to "run a script"),
            count = processes.sumOf { it.first.sessions.size },
            live = "open", columns = listOf("Name", "Id", "Kind", "State"),
        )
    }

    private fun process(p: LiveSessions.Process, own: Boolean): Item {
        val n = p.sessions.size
        val name = if (own) "This vektor" else p.label.ifEmpty { "a process" }
        return Item(
            "process:${p.pid}", name, "pid ${p.pid} · " + if (n == 0) "nothing open" else "$n open",
            cells = listOf("pid ${p.pid}", "process", if (n == 0) "nothing open" else "$n open"),
            mark = if (n == 0) nothing else open,
            details = listOf("Process" to "${p.pid}", "Up for" to since(p.startedAt), "Open" to "$n") + listOfNotNull(MemoryNow.footprintOf(p.pid)?.let { "Memory" to bytes(it) }),
            choices = if (n == 0) emptyList() else listOf(Choice(if (n == 1) "Terminate" else "Terminate all $n", Act.Close(p.pid.takeIf { !own }, "all", "every session of $name"), Ink.RED), back),
        )
    }

    private fun session(p: LiveSessions.Process, own: Boolean, s: LiveSessions.Row) = Item(
        "session:${p.pid}:${s.key.ifEmpty { "${s.kind}:${s.id}" }}", s.name, "#${s.id} · ${s.kind}" + if (s.running) " · running" else "",
        cells = listOf("#${s.id}", s.kind, if (s.running) "running" else "idle"),
        mark = open, indent = 2,
        details = listOfNotNull(
            "Kind" to s.kind, "State" to if (s.running) "running" else "open, idle", "Open for" to since(s.openedAt),
            s.scope.takeIf { it.isNotEmpty() }?.let { "Held by" to it }, "Session" to "#${s.id}", "Process" to "${p.pid}, " + if (own) "this vektor" else p.label,
        ),
        // A process of an earlier vektor gives no key: there the id has to do
        choices = listOf(Choice("Terminate", Act.Close(p.pid.takeIf { !own }, s.key.ifEmpty { "#${s.id}" }, s.name), Ink.RED), back),
    )

    fun models(listed: List<ModelsCommand.Listed>) = Page(
        "Models",
        listed.map { m ->
            Item(
                "model:${m.kind}:${m.name}", m.name,
                cells = listOf(m.kind, m.version, m.check.ifEmpty { "–" }, m.origin),
                mark = when (m.check) { "checked" -> Home.ON to Ink.GREEN; "failed" -> "✗" to Ink.RED; else -> nothing },
                details = listOfNotNull(
                    "Kind" to m.kind, m.version.takeIf { it.isNotEmpty() }?.let { (if (m.kind == "intent") "Version" else "Format") to it }, m.origin.takeIf { it.isNotEmpty() }?.let { "From" to it },
                    m.check.takeIf { it.isNotEmpty() }?.let { "Check" to it }, m.labels.takeIf { it.isNotEmpty() }?.let { "Labels" to labelsCell(it) }, "File" to inAmp(m.file),
                ),
                choices = listOfNotNull(
                    Choice("Open", Act.Type("val model = initModel(${m.name.quoted()})"), Ink.ACCENT),
                    Choice("Info", command("model", "info", m.name)),
                    Choice("Graph", command("model", "graph", m.name)).takeIf { OnnxCommand.graphsIn(ModelFolders.amp.modelDir(m.name) ?: m.file).isNotEmpty() },
                    Choice("Validation", command("model", "validate", m.name)).takeIf { m.kind == "intent" },
                    Choice("Check", command("model", "check", m.name)),
                    back,
                ),
            )
        },
        empty = "No models yet.",
        starts = listOf("vektor hf import owner/name" to "from Hugging Face", "vektor model build data.csv" to "train one"),
        count = listed.size, columns = listOf("Name", "Kind", "Version", "Check", "From"), stays = true,
    )

    /** The groups of models asked together, and the graphs merged from several: each merge is the group of the models in it */
    fun groups(asked: List<ModelGroup> = ModelGroups.all(), merged: List<MergedGraphs.Merged> = MergedGraphs.all()) = Page(
        "Groups",
        merged.map(::merged) + asked.map { g ->
            Item(
                "group:${g.env}:${g.name}", g.name, "${g.models.size} model${if (g.models.size == 1) "" else "s"} · env ${g.env}",
                cells = listOf("asked together", "${g.models.size}", g.env),
                details = listOf("Env" to g.env, "Models" to g.models.joinToString(", ").ifEmpty { "none" }),
                choices = listOfNotNull(
                    Choice("Open", Act.Type("val swarm = group(${g.name.quoted()})"), Ink.ACCENT),
                    Choice("Graph", command("group", "graph", g.name, "--env", g.env)).takeIf { g.models.isNotEmpty() }, back,
                ),
            )
        },
        empty = "No groups yet.",
        starts = listOf("vektor group add name model model" to "ask models together", "vektor onnx merge a b -o ab.onnx" to "merge graphs"),
        count = asked.size + merged.size, columns = listOf("Name", "Kind", "Models", "Env"),
    )

    private fun merged(m: MergedGraphs.Merged) = Item(
        "merged:${m.file.path}", m.name, "merged graph · ${m.parts.size} models · ${m.how}",
        cells = listOf("merged graph", "${m.parts.size}", ""),
        details = listOf(
            "Models" to m.parts.joinToString(", ") { it.key }, "Joined" to if (m.how == "parallel") "side by side" else "one after another", "Operators" to "${m.nodes}",
            "Ran on" to m.runtime, "Merged" to m.createdAt.take(10), "File" to inAmp(m.file),
        ),
        choices = listOf(
            Choice("Graph", command("onnx", "view", m.file.path), Ink.ACCENT),
            Choice("Open", Act.Type("val model = initModelOptimized(File(${m.file.path.quoted()}))")),
            Choice("Check", command("group", "check", m.name)),
            Choice("Info", command("group", "info", m.name)),
            Choice("JSON", command("group", "json", m.name)),
            Choice("Edit JSON", command("group", "json", m.name, "--edit")),
        ) + listOfNotNull(Choice("Debug", command("group", "debug", "--on", m.name)).takeIf { m.parts.any { it.debugParams.isNotEmpty() } }) + m.parts.filter { it.file.isFile }.take(MOST_PARTS).map { Choice("Graph of ${it.key}", command("onnx", "view", it.file.path)) } + back,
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
                    "package:${jar.name}", jar.name, listOfNotNull(meta?.version, bytes(jar.length())).joinToString(" · "),
                    cells = listOf(meta?.version.orEmpty(), bytes(jar.length()), meta?.description.orEmpty()),
                    details = listOfNotNull(meta?.name?.let { "Name" to it }, meta?.version?.let { "Version" to it }, meta?.description?.let { "About" to it }, "Size" to bytes(jar.length()), "File" to inAmp(jar)),
                    choices = listOf(
                        Choice("Open", Act.Type("val pack = initModel(${jar.name.quoted()})"), Ink.ACCENT),
                        Choice("Info", command("package", "info", jar.name)),
                        Choice("Config", command("package", "config", jar.name)),
                        back,
                    ),
                )
            },
            empty = "No packages yet.",
            starts = listOf("vektor package search" to "find one", "vektor package add x.jar" to "add one"),
            count = jars.size, columns = listOf("Jar", "Version", "Size", "About"),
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
        return Page(Home.RESOURCES, listOf(
            Item("ram", "Memory", "${bytes(taken)} of ${bytes(stats.physicalBytes)}", share = share(taken),
                details = listOf("Used" to bytes(taken), "Free" to bytes(stats.physicalBytes - taken), "Total" to bytes(stats.physicalBytes))),
            Item("cpu", "CPU", "${stats.processors} cores", share = stats.systemCpu.coerceAtLeast(0.0),
                details = listOf("Load" to percent(stats.systemCpu), "Cores" to "${stats.processors}")),
            Item("heap", "Heap", "${bytes(stats.heapUsedBytes)} of ${bytes(stats.heapMaxBytes)}", share = stats.heapShare,
                details = listOf("Used" to bytes(stats.heapUsedBytes), "Limit" to bytes(stats.heapMaxBytes), "Up for" to uptime(stats.uptime), "Threads" to "${stats.threads}", "CPU" to percent(stats.processCpu))),
            Item("pool", "Model pool", if (loaded.isEmpty()) "no model loaded" else "${about(loaded)} · ${loaded.size} loaded", share = share(total),
                details = listOfNotNull(
                    "Memory" to about(loaded),
                    "Models" to loaded.sortedByDescending { it.bytes }.joinToString(", ") { "${it.name} ${about(listOf(it))}" }.ifEmpty { "none loaded" },
                    "Runs" to "${loaded.sumOf { it.runs }}, ${loaded.sumOf { it.running }} now",
                    every.count { it.models == null }.takeIf { it > 0 }?.let { "Not counted" to "$it of an earlier vektor" },
                )),
            Item("own", "This vektor", bytes(own), share = share(own),
                details = listOfNotNull("Process" to "${here.pid}", "Sessions" to "${here.sessions.size}", "Serving" to "${stats.listening}") + models(here)),
        ) + here.models.orEmpty().map { model(here, it, total, ::share) } + others.flatMap { p ->
            val memory = MemoryNow.footprintOf(p.pid)
            val line = process(p, own = false)
            listOf(line.copy(mark = " " to Ink.PLAIN, note = memory?.let(::bytes) ?: "", share = memory?.let(::share), details = line.details + models(p))) + p.models.orEmpty().map { model(p, it, total, ::share) }
        })
    }

    /** What [models] took together; "about" when any of it is what files weigh and not a measure */
    private fun about(models: List<LiveSessions.Model>): String = (if (models.all { it.measured }) "" else "~") + bytes(models.sumOf { it.bytes })

    private fun models(p: LiveSessions.Process): List<Pair<String, String>> =
        listOf("Models" to when { p.models == null -> "not said by this earlier vektor"; p.models.orEmpty().isEmpty() -> "none loaded"; else -> "${about(p.models.orEmpty())} in ${p.models.orEmpty().size}" })

    private fun model(p: LiveSessions.Process, m: LiveSessions.Model, total: Long, share: (Long) -> Double) = Item(
        "usage:${p.pid}:${m.key}", m.name, "${about(listOf(m))} · ${m.runs} run${if (m.runs == 1) "" else "s"}" + if (m.running > 0) " · running" else "",
        indent = 2, share = share(m.bytes),
        details = listOfNotNull(
            "Kind" to m.kind,
            "Memory" to if (m.measured) bytes(m.bytes) else "~${bytes(m.bytes)}, from its files",
            "Share" to percent(if (total <= 0) 0.0 else m.bytes.toDouble() / total),
            "On disk" to bytes(m.fileBytes),
            "Runs" to "${m.runs}, ${m.running} now",
            m.runMillis?.let { "Run time" to "$it ms" + if (m.runs > 0) ", %.1f ms a run".format(java.util.Locale.US, it.toDouble() / m.runs) else "" },
            "Used by" to m.usedBy.joinToString(", ").ifEmpty { "nothing" },
            "Process" to "${p.pid}",
        ),
    )

    /** What More... has under its pages */
    fun interpreter() = Page(Home.INTERPRETER, listOf(
        entry("Functions", Act.Type(":api"), "Scripts"),
        entry("Examples", Act.Command("example"), "Scripts"),
        entry("Runs", Act.Type(":runs"), "Scripts"),
        entry("Learn", Act.Type(":docs"), "Help"),
        entry("Prompt commands", Act.Type(":help"), "Help"),
        entry("Command line", Act.Command("--help"), "Help"),
    ))

    private fun entry(name: String, act: Act, section: String) = Item(name, name, choices = listOf(Choice(name, act)), section = section)

    /** The status over the main menu, under what is open and serving */
    fun about(): List<Pair<String, String>> = listOf(
        "Env" to (ScriptEnvironments.current?.name ?: "default"),
        "AMP" to homely(AmpFolder.dir.path),
        "Version" to "${org.example.project.VektorBuild.version} · Kotlin ${Banner.kotlinVersion}",
    )

    /** A command line whose words may hold spaces, as [CommandLine.split] reads it back */
    internal fun command(vararg words: String) = Act.Command(words.joinToString(" ") { w -> if (w.all { !it.isWhitespace() && it != '"' && it != '\'' }) w else if ('"' in w) "'$w'" else "\"$w\"" })

    /** A file by its way from the AMP folder, which stands over the page */
    private fun inAmp(file: File): String = if (file.startsWith(AmpFolder.dir)) file.relativeTo(AmpFolder.dir).path else homely(file.path)

    private fun since(at: String): String = runCatching { uptime(Duration.between(Instant.parse(at), Instant.now())) }.getOrDefault("")
}
