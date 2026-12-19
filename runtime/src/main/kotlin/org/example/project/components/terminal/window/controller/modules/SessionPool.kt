package org.example.project.components.terminal.window.controller.modules

import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import java.io.File

/** Something an open session can provide and another can need: a BERT encoder by its folder, or one model session */
data class PoolKey(val kind: Kind, val name: String) {
    enum class Kind(val word: String) { ENCODER("the encoder"), MODEL("model") }

    override fun toString(): String = "${kind.word} '$name'"

    companion object {
        /** The encoder of [folder], by its canonical path, so two spellings of one folder are one key */
        fun encoder(folder: String): PoolKey = PoolKey(Kind.ENCODER, runCatching { File(folder).canonicalPath }.getOrDefault(folder))

        /** One session of a model: a swarm needs the very sessions it was opened over, not another one of the same name */
        fun modelSession(name: String, id: Int): PoolKey = PoolKey(Kind.MODEL, "$name #$id")
    }
}

/** What a session needs and nothing open provides: thrown before it answers, rather than failing on a closed session somewhere inside */
class MissingRequirementException(val dependent: String, val missing: Map<PoolKey, String?>) : IllegalStateException(
    "$dependent requires " + missing.entries.joinToString(" and ") { (key, why) -> "$key, which is not in session (${why ?: "it was closed or terminated"})" } +
        ". Open $dependent again, so it opens what it needs with it"
)

/**
 * How the pool closes and watches a session a scope may own: its close, whether it is closed, its ONNX Runtime
 * session when it is listed as a bare one, how many times it ran and whether it runs now
 */
class SessionControls(
    val close: () -> Unit,
    val isClosed: () -> Boolean,
    val ortSession: () -> ManagedSession? = { null },
    val runCount: () -> Int = { 0 },
    val isBusy: () -> Boolean = { false },
)

/** What owns sessions in the pool: each ort* scope (ortClosable, ortStatic, ortRequired, ortLimited, a timed scope) */
interface PoolOwner {
    /** How a console line names it: `ortStatic 'search'` */
    val ownerName: String
}

/** One session in the pool: what it provides and needs, how it is closed and watched, and the scope that owns it */
class PooledSession internal constructor(val handle: Any, val label: String) {
    internal val provides = HashSet<PoolKey>()
    internal val needs = HashSet<PoolKey>()
    // Read outside the pool's lock (a close, a label), so a list that is safe to read while one is added
    internal val closedChecks = java.util.concurrent.CopyOnWriteArrayList<() -> Boolean>()
    @Volatile internal var controls: SessionControls? = null

    /** The scope that owns it; null when none does, and it stays open until it is closed itself */
    @Volatile var owner: PoolOwner? = null
        internal set

    // When its owner took it, for "oldest first"
    internal var ownedSince: Long = 0

    val isClosed: Boolean get() = runCatching { closedChecks.any { it() } || controls?.isClosed?.invoke() == true }.getOrDefault(true)
    val runCount: Int get() = runCatching { controls?.runCount?.invoke() ?: 0 }.getOrDefault(0)
    val isBusy: Boolean get() = runCatching { controls?.isBusy?.invoke() ?: false }.getOrDefault(false)
    val ortSession: ManagedSession? get() = runCatching { controls?.ortSession?.invoke() }.getOrNull()

    /** The runs a timer saw last; more since means the session was used */
    @Volatile var seenRuns: Int = 0

    // The same for memory pressure, which looks on a clock of its own
    private var lookedAtRuns: Int = 0

    /** Not running, and it didn't run since the last look: a script between two calls of it is using it */
    fun isQuiet(): Boolean {
        val now = runCount
        return (now == lookedAtRuns && !isBusy).also { lookedAtRuns = now }
    }

    internal fun startWatching() {
        seenRuns = runCount
        lookedAtRuns = seenRuns
    }
}

/**
 * The sessions in the app and what holds them together. Every place a session is initialised adds it here: the model
 * sessions, the groups' swarms, the shared encoders, an intent model's head, and OrtScopes for everything a script
 * opens. Each ort* scope owns its sessions here, not in a list of its own, and frees them through here, which tells
 * whoever needed one why it went. A session that needs something calls [ensureRequirements] before it answers.
 *
 * Only declared links count: a package or listener open beside an ortRequired scope neither keeps it nor frees it
 * unless it needs what the scope owns.
 */
interface SessionPool {
    /**
     * Adds [handle], shown as [label], providing [provides] and needing [needs] while it is open; [isClosed] says when
     * it no longer is, [controls] how a scope closes and watches it. Adding a handle again adds to what it provides and
     * needs, and gives it controls when it had none
     */
    fun addSession(
        handle: Any,
        label: String,
        provides: Set<PoolKey> = emptySet(),
        needs: Set<PoolKey> = emptySet(),
        isClosed: () -> Boolean = { false },
        controls: SessionControls? = null,
    ): PooledSession

    /** [handle] is closed: it provides and needs nothing any more. [reason], when given, is what a session that needed it is told */
    fun removeSession(handle: Any, reason: String? = null)

    fun sessionOf(handle: Any): PooledSession?

    /** The session whose ONNX Runtime session is [ort]: the row of a bare ONNX session */
    fun sessionOfOrt(ort: ManagedSession): PooledSession?

    /** Every open session, oldest first */
    val liveSessions: List<PooledSession>

    /** [owner] owns [handle] from now on; the owner it had before, if any */
    fun assignOwner(handle: Any, owner: PoolOwner): PoolOwner?

    /** What [owner] owns, the oldest owned first */
    fun ownedBy(owner: PoolOwner): List<PooledSession>

    /** Every owned session, the oldest owned first */
    fun ownedSessions(): List<PooledSession>

    /** Everything [from] owns is [to]'s, in the same order: a scope asked for again as another kind */
    fun transferOwnership(from: PoolOwner, to: PoolOwner)

    /** Takes from [owner] the sessions it owns that [which] picks, for the caller to close: they stay in the pool until then */
    fun releaseOwned(owner: PoolOwner, which: (PooledSession) -> Boolean = { true }): List<PooledSession>

    /**
     * Closes [sessions], the last owned first, each whatever became of the one before it, after removing them with
     * [reason]; how many were open and closed. Never call it holding a lock: a close waits for the runs in flight
     */
    fun closeSessions(sessions: List<PooledSession>, reason: String): Int

    /** Whether an open session provides [key] */
    fun isAvailable(key: PoolKey): Boolean

    /** The open sessions, besides the [excluded] ones, that need something [handle] provides; as they are shown */
    fun dependentsOf(handle: Any, excluded: (Any) -> Boolean = { false }): List<String>

    /** What [handle] needs that no open session provides, with why it went when that is known; empty when all of it is there */
    fun missingRequirements(handle: Any): Map<PoolKey, String?>

    /** Throws [MissingRequirementException] when [handle] needs something no open session provides: the check before it answers */
    fun ensureRequirements(handle: Any) {
        val missing = missingRequirements(handle)
        if (missing.isNotEmpty()) throw MissingRequirementException(sessionOf(handle)?.label ?: "this model", missing)
    }
}

/** The app's one pool */
object ModelPool : SessionPool {
    // Oldest first; looked up by identity, since two sessions of one model are two entries
    private val sessions = ArrayList<PooledSession>()

    // Why each key that is no longer provided went, when whoever closed it said; forgotten once it is provided again
    private val gone = HashMap<PoolKey, String>()

    private var ownedCount = 0L

    // A session closed without saying so (Terminate on the page, a cancel) is dropped on the next read; under the lock
    private fun open(): List<PooledSession> {
        sessions.removeAll { it.isClosed }
        return sessions
    }

    private fun find(handle: Any): PooledSession? = sessions.firstOrNull { it.handle === handle }

    @Synchronized
    override fun addSession(handle: Any, label: String, provides: Set<PoolKey>, needs: Set<PoolKey>, isClosed: () -> Boolean, controls: SessionControls?): PooledSession {
        val session = find(handle) ?: PooledSession(handle, label).also { sessions += it }
        session.provides += provides
        session.needs += needs
        session.closedChecks += isClosed
        if (controls != null && session.controls == null) {
            session.controls = controls
            session.startWatching()
        }
        provides.forEach(gone::remove)
        return session
    }

    @Synchronized
    override fun removeSession(handle: Any, reason: String?) {
        val session = find(handle) ?: return
        sessions.remove(session)
        if (reason != null) session.provides.forEach { gone[it] = reason }
    }

    @Synchronized
    override fun sessionOf(handle: Any): PooledSession? = open().let { find(handle) }

    @Synchronized
    override fun sessionOfOrt(ort: ManagedSession): PooledSession? = sessions.firstOrNull { it.ortSession === ort }

    override val liveSessions: List<PooledSession> @Synchronized get() = open().toList()

    @Synchronized
    override fun assignOwner(handle: Any, owner: PoolOwner): PoolOwner? {
        val session = find(handle) ?: throw IllegalStateException("${handle::class.simpleName} is not in the session pool, so no scope can own it")
        val before = session.owner
        if (before !== owner) {
            session.owner = owner
            session.ownedSince = ++ownedCount
        }
        return before
    }

    @Synchronized
    override fun ownedBy(owner: PoolOwner): List<PooledSession> = open().filter { it.owner === owner }.sortedBy { it.ownedSince }

    @Synchronized
    override fun ownedSessions(): List<PooledSession> = open().filter { it.owner != null }.sortedBy { it.ownedSince }

    @Synchronized
    override fun transferOwnership(from: PoolOwner, to: PoolOwner) {
        sessions.filter { it.owner === from }.forEach { it.owner = to }
    }

    @Synchronized
    override fun releaseOwned(owner: PoolOwner, which: (PooledSession) -> Boolean): List<PooledSession> =
        open().filter { it.owner === owner && which(it) }.sortedBy { it.ownedSince }.onEach { it.owner = null }

    override fun closeSessions(sessions: List<PooledSession>, reason: String): Int = sessions.asReversed().count { s ->
        val wasOpen = !s.isClosed
        removeSession(s.handle, reason)
        val done = runCatching { s.controls?.close?.invoke() }
            .onFailure { logInternal("session pool: ${s.label} could not be closed: ${it.message}", LogLevel.ERROR) }
        done.isSuccess && wasOpen
    }

    @Synchronized
    override fun isAvailable(key: PoolKey): Boolean = open().any { key in it.provides }

    @Synchronized
    override fun dependentsOf(handle: Any, excluded: (Any) -> Boolean): List<String> {
        val all = open()
        val provided = find(handle)?.provides.orEmpty()
        if (provided.isEmpty()) return emptyList()
        return all.filter { s -> s.handle !== handle && !excluded(s.handle) && s.needs.any { it in provided } }.map { it.label }
    }

    @Synchronized
    override fun missingRequirements(handle: Any): Map<PoolKey, String?> {
        val all = open()
        val needs = find(handle)?.needs ?: return emptyMap()
        return needs.filter { key -> all.none { s -> s.handle !== handle && key in s.provides } }.associateWith { gone[it] }
    }
}
