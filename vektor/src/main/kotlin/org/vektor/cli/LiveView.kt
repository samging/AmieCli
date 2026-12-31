package org.vektor.cli

import org.example.project.components.terminal.window.controller.console.LiveSessions
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter

/**
 * The other processes that use this AMP folder, as the interpreter shows them: programs that use the library, other
 * `vektor run`s and prompts, each with its open sessions, asked live over its socket (LiveSessions). A session in one
 * of them is closed by `<pid>#<id>`, `<pid>:<name>` or `<pid>:all`, and the process goes on running.
 */
object LiveView {
    private val clock = DateTimeFormatter.ofPattern("HH:mm:ss").withZone(ZoneId.systemDefault())
    private val target = Regex("""^(\d+)(?:#(\d+)|:(.+))$""")

    /** Each other process, a line for it and one per session; empty when there is none */
    fun lines(): List<String> = LiveSessions.others().flatMap { p ->
        val since = runCatching { clock.format(Instant.parse(p.startedAt)) }.getOrDefault(p.startedAt)
        listOf("pid ${p.pid} · ${p.label.ifEmpty { "a process" }} · since $since" + if (p.sessions.isEmpty()) " · nothing open" else "") +
            p.sessions.map { s -> "  #${s.id}  ${s.name} · ${s.kind}" + (if (s.scope.isEmpty()) "" else " · ${s.scope}") + (if (s.running) " · running" else "") }
    }

    /** Whether [what] names a session of another process: `<pid>#<id>`, `<pid>:<name>` or `<pid>:all` */
    fun names(what: String): Boolean = target.matches(what.trim())

    /** Closes what [what] names in its process; what happened, in a line */
    fun terminate(what: String): String {
        val m = target.matchEntire(what.trim()) ?: return "Not a session of another process: <pid>#<id>, <pid>:<name> or <pid>:all"
        val pid = m.groupValues[1].toLong()
        val inside = if (m.groupValues[2].isNotEmpty()) "#${m.groupValues[2]}" else m.groupValues[3]
        val closed = LiveSessions.terminate(pid, inside) ?: return "No process $pid answers for this AMP folder; vektor session list shows those that do"
        return if (closed == 0) "Nothing named '$inside' is open in process $pid" else "$closed session${if (closed == 1) "" else "s"} closed in process $pid"
    }
}
