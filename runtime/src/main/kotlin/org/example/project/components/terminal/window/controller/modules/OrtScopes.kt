package org.example.project.components.terminal.window.controller.modules

import org.example.project.components.terminal.window.controller.util.ModelMemory
import org.example.project.components.terminal.conversion.NativeModel
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.MemoryWatch
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.imported.DjlModel
import org.example.project.components.terminal.window.controller.modelLoaders.aoti.AotiVectorModel
import org.example.project.components.terminal.window.controller.pluginEngine.JarPackageSession
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import java.util.ArrayDeque
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * What the blocks of a script hold: `ortClosable { }` closes what its block opened when the block ends, however it
 * ends. The others keep what their block opens across runs, under a name, until `ortScopes.free("name")`,
 * `ortScopes.freeAll()` or Terminate: `ortStatic("name") { }` for good, packages included, `ortRequired("name") { }`
 * while a session outside the required scopes needs what it holds (freed once none does, opened again by its block
 * when next run), `ortLimited("name", max) { }` at most [max] sessions, the oldest closed first when one more is
 * opened, `ortBounded("name", "4 GB") { }` as many as that much memory holds. The timed kind, freed once nothing has used it for a while, is the app's own (the assistant's model), no
 * longer a script function. What is opened outside every block stays open as it always has.
 *
 * Each scope ([OrtScope] and its kinds) owns its sessions in the [SessionPool] and frees them through it, which tells
 * a session that needed one why it went. Everything a script opens is added to the pool here, in a block or not.
 * This object keeps only what belongs to no one scope: the blocks each thread is inside, the named scopes, and the
 * one timer the timed and required scopes share.
 *
 * The block in force belongs to the thread: blocks nest, the innermost decides, and work another thread does inside
 * a block is not tracked, so it stays open like a bare initModel, which is the safe direction. A template started in
 * a block is the exception, since it is the script's own work carried on elsewhere: its thread starts inside that
 * block ([carrying]), what it opens is the block's, and when an ortClosable block ends the templates started in it
 * end first ([startedIn]), then what they and the block opened is closed. An ortAsync block is the same on a thread
 * of its own: an ortClosable there, inside the block it was started in, ending with it ([OrtJobs]). Only the script's own
 * calls report here ([opened]), never ModelSessions.acquire or anything lower: a listener opens its model on the
 * calling thread too, and serve("x") inside a closable must not lose it.
 *
 * A name is one scope: asking for it again with another block function, or other settings, makes it a scope of the
 * new kind that owns what the old one owned, and says so.
 *
 * When memory runs short, MemoryWatch asks for the oldest idle session of the timed and limited scopes, one at a time
 * ([freeOldestIdle]). Those only keep something to save opening it again; a static scope was told to keep it.
 */
object OrtScopes {
    private val pool: SessionPool get() = ModelPool

    // The kept scopes by name, which outlive their blocks. A closable lives only as long as its block
    private val kept = HashMap<String, OrtScope>()

    // The blocks the thread is inside, the innermost on top; nothing is set on a thread outside every block
    private val blocks = ThreadLocal<ArrayDeque<OrtScope>>()

    // The one timer of the timed and required scopes, a daemon thread made when the first of them owns something
    private val timer by lazy { Executors.newSingleThreadScheduledExecutor { r -> Thread(r, "ortScopes-timer").apply { isDaemon = true } } }
    private var alarm: ScheduledFuture<*>? = null

    internal fun <T> closable(name: String, block: () -> T): T {
        val scope = ClosableScope(name.trim().ifEmpty { "closable" })
        try {
            return within(scope, block)
        } finally {
            scope.end()
        }
    }

    /** The block in force on this thread, for a template started here to carry to its own; null outside every block */
    internal fun inForce(): Any? = blocks.get()?.peek()

    /** [end] runs when [scope], from [inForce], ends, if it is an ortClosable block; the kept scopes keep sessions, not runs */
    internal fun startedIn(scope: Any?, end: () -> Unit) {
        if (scope !is ClosableScope) return
        scope.runs += end
        if (scope.ended) end()
    }

    /** Runs [block] inside [scope], from [inForce], as a template's thread starts inside the block that started it */
    internal fun <T> carrying(scope: Any?, block: () -> T): T = if (scope is OrtScope) within(scope, block) else block()

    internal fun <T> static(name: String, block: () -> T): T = within(kept(name, "static") { StaticScope(it) }, block)

    internal fun <T> timed(name: String, idleSeconds: Int, block: () -> T): T {
        require(idleSeconds > 0) { "timed scope '$name': idleSeconds must be at least 1, not $idleSeconds" }
        return within(kept(name, "timed") { TimedScope(it, idleSeconds) }, block)
    }

    /** See [RequiredScope] */
    internal fun <T> required(name: String, block: () -> T): T = within(kept(name, "required") { RequiredScope(it) }, block)

    internal fun <T> limited(name: String, max: Int, block: () -> T): T {
        require(max > 0) { "ortLimited '$name': max must be at least 1, not $max" }
        val scope = kept(name, "limited") { LimitedScope(it, max) }
        // A smaller max than before lets the oldest go now
        scope.afterAdmit()
        return within(scope, block)
    }

    /** See [BoundedScope]; [max] is "4 GB" or "512 MB" */
    internal fun <T> bounded(name: String, max: String, block: () -> T): T {
        val most = requireNotNull(ModelMemory.parse(max)) { "ortBounded '$name': max is an amount of memory such as \"4 GB\" or \"512 MB\", not \"$max\"" }
        val scope = kept(name, "bounded") { BoundedScope(it, most) } as BoundedScope
        return scope.during { within(scope, block) }
    }

    /**
     * The scope of [name] ([unnamed] when it is blank) as [make] asks for it: the one there, or a new one that owns
     * what the one before owned
     */
    private fun kept(name: String, unnamed: String, make: (String) -> OrtScope): OrtScope {
        val wanted = name.trim().ifEmpty { unnamed }
        val asked = make(wanted)
        var said: String? = null
        val scope = synchronized(this) {
            val before = kept[wanted]
            val scope = when {
                before == null -> asked.also { kept[wanted] = it }
                before.hasSettings(asked) -> before
                else -> {
                    pool.transferOwnership(before, asked)
                    kept[wanted] = asked
                    said = "'$wanted' was ${before.settings}, it is ${asked.settings} now, with what it holds"
                    asked
                }
            }
            scope.usedAt = System.currentTimeMillis()
            rearm()
            scope
        }
        said?.let { logInternal("${scope.call} $it") }
        return scope
    }

    private fun <T> within(scope: OrtScope, block: () -> T): T {
        val stack = blocks.get() ?: ArrayDeque<OrtScope>().also { blocks.set(it) }
        stack.push(scope)
        scope.inside.incrementAndGet()
        try {
            return block()
        } finally {
            scope.inside.decrementAndGet()
            stack.pop()
            if (stack.isEmpty()) blocks.remove()
        }
    }

    /** A model's session from initModel; [new] is whether this call opened it */
    internal fun opened(session: ModelSession, new: Boolean): ModelSession = session.also {
        admit(new, it, "model ${it.name} #${it.id}", SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.running > 0 }))
    }

    /** A group's swarm from group(); [new] is whether this call opened it */
    internal fun opened(swarm: ModelSwarm, new: Boolean): ModelSwarm = swarm.also {
        admit(new, it, "group ${it.name} #${it.id}", SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.running > 0 }))
    }

    /** A package session, which is new on every initModel, or a speech model's, which [new] says */
    internal fun opened(session: JarPackageSession, new: Boolean = true): JarPackageSession = session.also {
        admit(new, it, "${if (it.speechModel == null) "package" else "speech model"} ${it.shownName} #${it.id}",
            SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.running > 0 }))
    }

    /** A TorchScript or TensorFlow model from a file or an imported folder, new on every call */
    internal fun opened(model: DjlModel): DjlModel = model.also {
        admit(true, it, "${it.engine} ${it.name} #${it.id}", SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.running > 0 }))
    }

    /** A numeric-vector model on the AOTI runtime, new on every call; it holds no ORT session */
    internal fun opened(model: AotiVectorModel): AotiVectorModel = model.also {
        admit(true, it, "aoti ${it.name} #${it.id}", SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.busy }))
    }

    /**
     * A model on a native runtime (ExecuTorch from initModelOptimized, CoreML or AOTI from initModel); [new] is whether this
     * call opened it, since a program is open once, as a model's session is. It holds no ORT session
     */
    internal fun opened(model: NativeModel, new: Boolean): NativeModel = model.also {
        admit(new, it, "${it.runtime} ${it.name} #${it.id}", SessionControls(it::close, { it.closed }, runCount = { it.runs }, isBusy = { it.running > 0 }))
    }

    /** A model that is its one ONNX Runtime session, importModelOnnx's or the default model, new on every call */
    internal fun <M : InteractionModel> opened(model: M, what: String, ort: () -> ManagedSession?): M = model.also {
        admit(true, it, what, SessionControls(it::close, { ort()?.isCancelled != false }, ort, { ort()?.runs ?: 0 }, { (ort()?.running ?: 0) > 0 }))
    }

    // Adds what a script opened to the pool, and gives it to the scope in force, if any, as that scope's kind says
    private fun admit(new: Boolean, handle: Any, what: String, controls: SessionControls) {
        // A job a scope's close ends goes with the session
        val ending = SessionControls({ ModelJobs.endOn(handle); controls.close() }, controls.isClosed, controls.ortSession, controls.runCount, controls.isBusy)
        pool.addSession(handle, what, controls = ending)
        val scope = blocks.get()?.peek()?.takeUnless { it is ClosableScope && it.ended } ?: return
        val before = pool.sessionOf(handle)?.owner as? OrtScope
        val said = when {
            before === scope -> {
                if (scope is BoundedScope) pool.renew(handle)
                null
            }
            scope.keeps -> {
                pool.assignOwner(handle, scope)
                when {
                    before != null -> "$what moved here from ${before.named}, which no longer closes it"
                    new && scope is RequiredScope -> "$what is kept while an open model needs it"
                    new -> "$what is kept until it is freed or terminated"
                    else -> "$what was open already, it is kept here now"
                }
            }
            new -> {
                pool.assignOwner(handle, scope)
                null
            }
            else -> "$what was open already, so it is used and left open"
        }
        synchronized(this) { rearm() }
        said?.let { logInternal("${scope.call} '${scope.name}': $it") }
        scope.afterAdmit()
        if (scope.yields) MemoryWatch.ensureRunning()
    }

    // Sets the one alarm to the nearest look a kept scope asks for; under the lock
    private fun rearm() {
        alarm?.cancel(false)
        alarm = null
        val now = System.currentTimeMillis()
        val next = kept.values.mapNotNull { it.nextLook(now) }.minOrNull() ?: return
        alarm = timer.schedule(::expire, (next - now).coerceAtLeast(0) + 50, TimeUnit.MILLISECONDS)
    }

    // The alarm: each kept scope does what its kind does when the timer looks. Whatever goes wrong here, the next
    // alarm is set, or no timed or required scope is ever freed again
    private fun expire() {
        val now = System.currentTimeMillis()
        try {
            synchronized(this) { kept.values.toList() }.forEach { scope ->
                runCatching { scope.onTimer(now) }.onFailure { logInternal("${scope.ownerName}: ${it.message}", LogLevel.ERROR) }
            }
        } finally {
            synchronized(this) { rearm() }
        }
    }

    /** Whether a timed or limited scope owns something, which memory pressure could close: what the watch stays up for */
    internal fun holdsYielding(): Boolean = pool.ownedSessions().any { (it.owner as? OrtScope)?.yields == true }

    /**
     * Closes the oldest session of a timed or limited scope that nothing uses, because of [why], with one console line;
     * false when there is none. Left alone are what runs, what a block still going owns, and what a job waits for or
     * asks. Every session is looked at each time, so a run since the last look counts for all of them
     */
    internal fun freeOldestIdle(why: String): Boolean {
        val idle = pool.ownedSessions().filter { (it.owner as? OrtScope)?.yields == true }.filter { it.isQuiet() }
        val oldest = idle.firstOrNull { s -> (s.owner as OrtScope).inside.get() == 0 && !ModelJobs.touch(s.handle) } ?: return false
        val scope = oldest.owner as? OrtScope ?: return false
        val released = pool.releaseOwned(scope) { it === oldest }
        if (released.isEmpty()) return false
        pool.closeSessions(released, "closed by ${scope.call} '${scope.name}': $why")
        logInternal("${scope.call} '${scope.name}': $why, so ${oldest.label}, its oldest idle session, closed")
        return true
    }

    /** One line per kept scope that holds something, also printed to the console */
    fun print(): List<String> {
        val lines = pool.ownedSessions().groupBy { it.owner }
            .mapNotNull { (owner, owned) -> (owner as? OrtScope)?.takeIf { it.keeps }?.let { it to owned } }
            .map { (scope, owned) -> "${scope.name}: ${owned.joinToString { it.label }}${scope.printNote}" }
        logInternal(
            if (lines.isEmpty()) "ortScopes: nothing is kept; val m by ortStatic(\"name\") { initModel(\"x\") } keeps what it opens"
            else "ortScopes (${lines.size}):\n" + lines.joinToString("\n") { "  $it" }
        )
        return lines
    }

    /** Closes what the kept scope holds, the last opened first; how many were closed */
    fun free(name: String): Int {
        val wanted = name.trim()
        val scope = synchronized(this) { kept[wanted] }
            ?: return 0.also { logInternal("ortScopes: no static, required, limited or bounded scope '$wanted'", LogLevel.ERROR) }
        return scope.freeOwned("freed with ortScopes.free(\"$wanted\")").also {
            synchronized(this) { rearm() }
            logInternal("ortScopes: '$wanted' freed, $it closed")
        }
    }

    /** Closes what every kept scope holds, the last opened first; how many were closed */
    fun freeAll(): Int {
        val scopes = synchronized(this) { kept.values.toList() }
        val owned = pool.ownedSessions().filter { s -> scopes.any { it === s.owner } }
        val released = scopes.flatMap { scope -> pool.releaseOwned(scope) { s -> owned.any { it === s } } }.sortedBy { it.ownedSince }
        return pool.closeSessions(released, "freed with ortScopes.freeAll()").also {
            synchronized(this) { rearm() }
            logInternal("ortScopes: every kept scope freed, $it closed")
        }
    }

    /** The words the row of [session] gives what holds it, such as `static search` or `closable`; null when nothing does */
    internal fun scopeOf(session: Any): String? = pool.sessionOf(session)?.let(::label)

    /** [scopeOf] for a row that lists the ONNX Runtime session itself */
    internal fun scopeOfOrt(session: ManagedSession): String? = pool.sessionOfOrt(session)?.let(::label)

    private fun label(session: PooledSession): String? {
        val scope = session.owner as? OrtScope ?: return null
        return scope.label(pool.ownedBy(scope).size)
    }
}
