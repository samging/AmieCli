package org.example.project.components.terminal.window.controller.runtime

import kotlinx.serialization.Serializable
import org.example.project.components.terminal.conversion.GraphViewer
import org.example.project.components.terminal.window.controller.console.logInternal

/**
 * What answers at an address of this process now: the models serve() left listening, the adapters and the graphs shown.
 * LiveSessions tells it to the other processes of the AMP folder, so one terminal can list them all (`vektor served`).
 */
object Served {
    const val MODEL = "model"
    const val ADAPTER = "adapter"
    const val GRAPH = "graph"

    /**
     * One address. [model] is what is behind it: the model's name, or the file of a graph. An adapter says what the
     * model [takes], the others it keeps in memory ([kept]), how often it changed ([switches]) and why it isn't on
     * ExecuTorch ([note]). An address that needs a key only says so ([locked]): the key is told to nobody.
     */
    @Serializable
    data class Entry(
        val kind: String, val name: String, val model: String, val url: String, val since: String = "",
        val takes: List<String> = emptyList(), val kept: List<String> = emptyList(),
        val requests: Int = 0, val errors: Int = 0, val switches: Int = 0, val note: String? = null, val locked: Boolean = false,
    ) {
        /** Names one entry among all of a process, whatever else has its name */
        val key: String get() = "$kind:$name"
    }

    /** A process and what answers in it */
    @Serializable
    data class Process(val pid: Long, val label: String, val entries: List<Entry>)

    /** Whether something here was closed by [stop]: a process kept up only to serve then ends with the last of it */
    @Volatile var stoppedByHand: Boolean = false
        private set

    val anyListening: Boolean get() = ModelServer.anyListening || Adapters.anyListening || GraphViewer.all.isNotEmpty()

    fun here(): List<Entry> =
        ModelServer.listening.mapNotNull(ModelServer::stats).map { s ->
            Entry(MODEL, s.name, s.name, s.url, "${s.startedAt}", listOf("text"), requests = s.requests, errors = s.errors, locked = s.locked)
        } + Adapters.all.map { a ->
            Entry(ADAPTER, a.name, a.model, a.url, "${a.startedAt}", a.takes, a.loaded - a.model, a.requests, switches = a.switches, note = a.note, locked = a.settings.apiKey != null)
        } + GraphViewer.all.map { g -> Entry(GRAPH, g.name, g.model.path, g.url, "${g.startedAt}") }

    /** Stops what [what] names here, an entry's key or its name; how many were stopped */
    fun stop(what: String): Int {
        val gone = here().filter { it.key == what || it.name == what }
        if (gone.isEmpty()) return 0
        stoppedByHand = true
        gone.forEach { e ->
            when (e.kind) {
                MODEL -> ModelServer.stop(e.name)
                ADAPTER -> Adapters[e.name]?.close()
                GRAPH -> GraphViewer.all.filter { it.name == e.name }.forEach { it.close() }
            }
            logInternal("${e.kind} '${e.name}': stopped by hand, ${e.url}")
        }
        return gone.size
    }
}
