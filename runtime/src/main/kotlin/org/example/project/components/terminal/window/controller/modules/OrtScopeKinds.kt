package org.example.project.components.terminal.window.controller.modules

import org.example.project.components.terminal.window.controller.util.bytes
import org.example.project.components.terminal.window.controller.util.ModelMemory
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

/**
 * One ort* scope. Its sessions are its own in the [SessionPool] (it is their [PoolOwner]), and each kind decides there
 * what it keeps and when it lets go: a closable when its block ends, a timed one after it went unused, a limited one
 * past its maximum, a required one once no session outside the required scopes needs what it owns, a static one
 * never by itself. [OrtScopes] keeps the blocks a thread is inside and the one timer, and asks the scope the rest.
 */
internal sealed class OrtScope(val name: String) : PoolOwner {
    protected val pool: SessionPool get() = ModelPool

    /** "static", the word a row shows */
    abstract val word: String

    /** "ortStatic", the call a console line names */
    abstract val call: String

    /** Whether it keeps what its block opens after the block ends */
    open val keeps: Boolean get() = true

    /** Whether memory pressure may close its idle sessions: it only keeps them to save opening them again */
    open val yields: Boolean get() = false

    override val ownerName: String get() = "$call '$name'"

    /** How many threads are inside its block now: a block going on is using what it owns */
    val inside = AtomicInteger()

    /** When it was last used: its block entered, or a session it owns ran (seen when the timer looks) */
    @Volatile var usedAt: Long = System.currentTimeMillis()

    /** "closable", or "static search" for one with a name of its own */
    val named: String get() = if (name == word) word else "$word $name"

    /** What it is, for the line that says it changed: "static", "timed (idle 40s)", "limited (3 at most)" */
    open val settings: String get() = word

    /** What it owns, the oldest first */
    fun sessions(): List<PooledSession> = pool.ownedBy(this)

    /** How a session's row says it: "static search", "timed search, 40s left", "limited pool, 2 of 3" */
    open fun label(owned: Int): String = named

    /** What ortScopes.print adds after what it owns */
    open val printNote: String get() = ""

    /** Whether it is the same scope as one asked for with these settings; otherwise it is made anew with what it owns */
    abstract fun hasSettings(other: OrtScope): Boolean

    /** What it does once it owns one more session: a limited scope lets its oldest go */
    open fun afterAdmit() {}

    /** When the timer should next look at it; null when it needs no look */
    open fun nextLook(now: Long): Long? = null

    /** What it does when the timer looks; its closes run outside every lock */
    open fun onTimer(now: Long) {}

    /** Closes everything it owns, the last owned first; how many were open */
    fun freeOwned(reason: String): Int = pool.closeSessions(pool.releaseOwned(this), reason)
}

/** ortClosable: what its block opened is closed when the block ends, however it ends, with the templates started in it first */
internal class ClosableScope(name: String) : OrtScope(name) {
    override val word = "closable"
    override val call = "ortClosable"
    override val keeps get() = false
    override fun hasSettings(other: OrtScope) = other === this

    // What ends the templates started in the block; the last started goes first
    val runs = CopyOnWriteArrayList<() -> Unit>()
    @Volatile var ended = false

    fun end() {
        // A stopped script gets here interrupted, which would cut short the waits that keep a close from what still runs
        val stopped = Thread.interrupted()
        runs.asReversed().forEach { end ->
            runCatching(end).onFailure { logInternal("ortClosable '$name': a template it started could not be ended: ${it.message}", LogLevel.ERROR) }
        }
        ended = true
        freeOwned("closed when ortClosable '$name' ended")
        if (stopped) Thread.currentThread().interrupt()
    }
}

/** ortStatic: keeps what its block opens, packages included, until it is freed or terminated */
internal class StaticScope(name: String) : OrtScope(name) {
    override val word = "static"
    override val call = "ortStatic"
    override fun hasSettings(other: OrtScope) = other is StaticScope
}

/** The timed kind, the app's own (the assistant's model): freed once nothing used what it owns for [idleSeconds] */
internal class TimedScope(name: String, val idleSeconds: Int) : OrtScope(name) {
    override val word = "timed"
    override val call = "timed scope"
    override val yields get() = true
    override val settings get() = "$word (idle ${idleSeconds}s)"
    override val printNote get() = " (timed, ${secondsLeft()}s left)"
    override fun hasSettings(other: OrtScope) = other is TimedScope && other.idleSeconds == idleSeconds
    override fun label(owned: Int) = "$named, ${secondsLeft()}s left"

    private val deadline: Long get() = usedAt + idleSeconds * 1000L
    private fun secondsLeft(now: Long = System.currentTimeMillis()): Long = ((deadline - now + 999) / 1000).coerceAtLeast(0)

    override fun nextLook(now: Long): Long? = if (sessions().isEmpty()) null else deadline

    // A session that ran since the last look, or runs, or has a job on it, or a block going on, counts as used
    override fun onTimer(now: Long) {
        val owned = sessions()
        if (owned.isEmpty()) return
        owned.forEach { s ->
            val runs = s.runCount
            if (runs != s.seenRuns || s.isBusy || inside.get() > 0 || ModelJobs.touch(s.handle)) {
                s.seenRuns = runs
                usedAt = now
            }
        }
        if (deadline > now) return
        val closed = freeOwned("freed by timed scope '$name' after ${idleSeconds}s unused")
        logInternal("timed scope '$name': nothing used it for ${idleSeconds}s, $closed closed")
    }
}

/** ortLimited: at most [max] sessions, the oldest closed first when one more is opened */
internal class LimitedScope(name: String, val max: Int) : OrtScope(name) {
    override val word = "limited"
    override val call = "ortLimited"
    override val yields get() = true
    override val settings get() = "$word ($max at most)"
    override fun hasSettings(other: OrtScope) = other is LimitedScope && other.max == max
    override fun label(owned: Int) = "$named, $owned of $max"
    override val printNote get() = " (limited, ${sessions().size} of $max)"

    override fun afterAdmit() {
        val owned = sessions()
        if (owned.size <= max) return
        val over = owned.take(owned.size - max)
        val released = pool.releaseOwned(this) { s -> over.any { it === s } }
        if (released.isEmpty()) return
        pool.closeSessions(released, "closed by ortLimited '$name', which keeps $max at most")
        logInternal("ortLimited '$name': $max kept at most, so ${released.joinToString { it.label }} closed")
    }
}

/**
 * ortBounded: keeps what its blocks open while that takes [max] bytes of memory at most, and closes the one asked for longest
 * ago when it takes more. What counts is what each took when it was loaded, its weights at least ([ModelMemory.bytesOf]), a shared encoder once. What the
 * block going on opened is never closed by it, since the block hands it out: a model bigger than [max] is kept alone, and said
 */
internal class BoundedScope(name: String, val max: Long) : OrtScope(name) {
    override val word = "bounded"
    override val call = "ortBounded"
    override val yields get() = true
    override val settings get() = "$word (${bytes(max)} at most)"
    override fun hasSettings(other: OrtScope) = other is BoundedScope && other.max == max
    override fun label(owned: Int) = "$named, ${bytes(taken(sessions()))} of ${bytes(max)}"
    override val printNote get() = " (bounded, ${bytes(taken(sessions()))} of ${bytes(max)})"

    // For each block going on, the newest session there when it began: what came after is a block's own
    private val began = CopyOnWriteArrayList<Mark>()
    private class Mark(val newest: Long)

    private fun taken(of: List<PooledSession>): Long = ModelMemory.bytesOf(of.map { it.ortSession ?: it.handle })

    fun <T> during(block: () -> T): T {
        // A smaller max than before lets the oldest go now
        fit(closable().filter { it !== sessions().lastOrNull() })
        val mark = Mark(sessions().lastOrNull()?.ownedSince ?: 0)
        began += mark
        try {
            return block()
        } finally {
            began.removeIf { it === mark }
        }
    }

    // All but what a block still going opened or asked for, which it hands out
    private fun closable(): List<PooledSession> = (began.minOfOrNull { it.newest } ?: Long.MAX_VALUE).let { before -> sessions().filter { it.ownedSince <= before } }

    override fun afterAdmit() {
        fit(closable())
        val left = sessions()
        val taken = taken(left)
        if (taken > max) logInternal("ortBounded '$name': ${left.joinToString { it.label }} ${if (left.size == 1) "takes" else "take"} ${bytes(taken)}, more than its ${bytes(max)}, and ${if (left.size == 1) "is" else "are"} kept: the block that is running opened it", LogLevel.ERROR)
    }

    /** Lets go of [may], the oldest first, until the rest fits */
    private fun fit(may: List<PooledSession>) {
        var left = sessions()
        val over = ArrayList<PooledSession>()
        for (oldest in may) {
            if (taken(left) <= max) break
            over += oldest
            left = left.filter { it !== oldest }
        }
        val released = if (over.isEmpty()) return else pool.releaseOwned(this) { s -> over.any { it === s } }
        if (released.isEmpty()) return
        pool.closeSessions(released, "closed by ortBounded '$name', which keeps ${bytes(max)} at most")
        logInternal("ortBounded '$name': ${bytes(max)} kept at most, so ${released.joinToString { it.label }} closed")
    }
}

/**
 * ortRequired: keeps what its block opens while a session outside the required scopes needs it, as the pool says (a
 * group over a model opened in the block, say). Once none does, and its block isn't going and nothing it owns runs or
 * has a job on it, it is freed, and the block opens it again when next run. Other sessions don't count
 */
internal class RequiredScope(name: String) : OrtScope(name) {
    override val word = "required"
    override val call = "ortRequired"
    override val printNote get() = " (required: freed once no open model needs it)"
    override fun hasSettings(other: OrtScope) = other is RequiredScope
    override fun label(owned: Int) = "$named, while a model needs it"

    override fun nextLook(now: Long): Long? = if (sessions().isEmpty()) null else now + LOOK_MS

    override fun onTimer(now: Long) {
        val owned = sessions()
        if (owned.isEmpty() || inside.get() > 0 || owned.any { it.isBusy || ModelJobs.touch(it.handle) }) return
        // The required scopes don't keep each other: two of them needing each other's would never be freed
        val required = pool.ownedSessions().filter { it.owner is RequiredScope }
        val needed = owned.any { s -> pool.dependentsOf(s.handle) { h -> required.any { it.handle === h } }.isNotEmpty() }
        if (needed) return
        val closed = freeOwned("freed with ortRequired '$name' once no open model needed it")
        logInternal("ortRequired '$name': no open model needs what it holds, $closed closed; its block opens it again when next run")
    }

    companion object {
        /** How often it asks the pool whether a session still needs what it owns */
        const val LOOK_MS = 2000L
    }
}
