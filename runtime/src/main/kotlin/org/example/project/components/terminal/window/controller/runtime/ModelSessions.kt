package org.example.project.components.terminal.window.controller.runtime

import org.example.project.components.terminal.window.controller.util.HoldsMemory
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modules.ModelPool
import org.example.project.components.terminal.window.controller.modules.PoolKey
import vektor.Ask
import org.example.project.components.terminal.initModel.InitModel
import org.example.project.components.terminal.window.controller.modelLoaders.bert.BertOpeners
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.modules.ModelGroups
import org.example.project.components.terminal.window.controller.modules.ModelJobs
import org.example.project.components.terminal.window.controller.modules.moduleDir
import org.example.project.components.terminal.window.controller.modules.readModule
import java.io.File
import java.time.Instant
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * One open intent model: the encoder and the exported head behind the `inference / getStatus / close` interface.
 * Every `initModel("name")` makes one, and the Models page lists them so any of them can be terminated there.
 */
class ModelSession internal constructor(
    val id: Int,
    val name: String,
    model: InteractionModel,
    /** "intent model", or "collection" when the name is a collection of models opened together */
    val kind: String = "intent model",
    logFile: File = File(moduleDir(name), "sessions.log"),
    /** False when the model's manifest says so: the log keeps each text's length, not the text */
    val keepTexts: Boolean = true,
    /** On the GPU: a session of its own, beside one on the CPU */
    val gpu: Boolean = false,
    /** False for a model that writes text: the log keeps each answer's length, not the answer */
    val keepAnswers: Boolean = true,
    /** An intent model whose encoder's weights are mapped from a file (initModelBounded) */
    val bounded: Boolean = false,
) : InteractionModel, HoldsMemory {
    val openedAt: Instant = Instant.now()
    private val runningCount = AtomicInteger()
    private val runCount = AtomicInteger()
    private val answerNanos = AtomicLong()

    // The model behind the session, which a new head takes the place of while the session stays open ([swap])
    private val live = LiveModel(model)
    override val holders: List<Any> get() = listOf(live.current)

    /** How many times a new head took the place of the one the session answered with */
    val headSwaps: Int get() = live.swaps

    /** What this session was asked and answered; also appended to AMP/models/intents/<name>/sessions.log */
    val log = SessionLog(name, id, logFile, keepTexts = keepTexts, keepAnswers = keepAnswers)

    /** Calls of inference in flight right now */
    val running: Int get() = runningCount.get()
    val runs: Int get() = runCount.get()

    /** The time it took to answer, over every run */
    val answerMillis: Long get() = answerNanos.get() / 1_000_000

    /** When it last answered; null before its first run */
    @Volatile var lastRunAt: Instant? = null
        private set

    // Taken by the one close() that does the work: two at once (Terminate and a script's close) mustn't both close the
    // model, which would give its shared encoder back twice
    private val closing = AtomicBoolean()

    /** Closed, or being closed: such a session is never handed out again */
    val closed: Boolean get() = closing.get()

    // In the pool as what it is: a swarm over it needs this very session
    init {
        ModelPool.addSession(this, "model $name #$id", provides = setOf(PoolKey.modelSession(name, id)), isClosed = { closed })
    }

    override fun inference(text: String): List<String> = inference(text, Ask.INFERENCE)

    override fun inference(text: String, ask: Ask): List<String> {
        check(!closed) { "Model $name (#$id) is closed" }
        runningCount.incrementAndGet()
        val begun = System.nanoTime()
        try {
            // A plain inference goes through the model's own entry point; predict and scores say what they are for
            val answer = if (ask == Ask.INFERENCE) live.inference(text) else live.inference(text, ask)
            return answer.also { log.run(text, it, (System.nanoTime() - begun) / 1_000_000) }
        } catch (e: Throwable) {
            log.error(text, e)
            throw e
        } finally {
            answerNanos.addAndGet(System.nanoTime() - begun)
            runningCount.decrementAndGet()
            runCount.incrementAndGet()
            lastRunAt = Instant.now()
        }
    }

    override fun getStatus(): Any = live.getStatus()

    override val abilities: Set<String> get() = live.abilities

    /**
     * [next] answers this session from now on, and the model before is closed once the answers in flight on it
     * are done: what a fine-tune, a build or a rollback of the model does to its open session, so a script or a
     * swarm holding it goes on with the new head under the same id. [note] goes to the session's log. False, and
     * [next] closed, when the session is closed already.
     */
    fun swap(next: InteractionModel, note: String): Boolean {
        val old = synchronized(this) {
            if (closed) {
                runCatching { next.close() }
                return false
            }
            live.swap(next)
        }
        runCatching { old.close() }.onFailure { logInternal("model $name (#$id): the head before could not be closed: ${it.message}", LogLevel.ERROR) }
        log.add("swap", note)
        logInternal("model $name (#$id): $note")
        return true
    }

    /** Closes the head session and the encoder; a second call, even one at the same time, does nothing */
    override fun close() {
        if (!closing.compareAndSet(false, true)) return
        ModelJobs.endOn(this)
        synchronized(this) {
            runCatching { live.close() }.onFailure { logInternal("model $name (#$id): close failed: ${it.message}", LogLevel.ERROR) }
        }
        ModelSessions.unregister(this)
        ModelPool.removeSession(this)
        log.add("close", "closed after $runs runs")
        logInternal("model $name (#$id): closed after $runs runs")
    }

    override fun toString(): String = "#$id $name · ${if (running > 0) "running $running" else "idle"} · runs $runs"
}

/** The open intent model sessions, so the Models page can show and terminate them */
object ModelSessions {
    private val ids = AtomicInteger()
    private val sessions = linkedMapOf<Int, ModelSession>()

    val all: List<ModelSession> @Synchronized get() = sessions.values.toList()

    /** Opens the model a session answers with, from the module as it is on disk; the tests hand in their own */
    internal var opener: (String) -> InteractionModel = { if (TextModels.has(it)) TextModels.open(it) else InitModel(it, BertOpeners.all).create() }

    /**
     * The open sessions of [name] answer with the model as it is on disk now: for each, a new model is opened on
     * the head it has, put in the session's place, and the one before is closed once its answers in flight are
     * done ([ModelSession.swap]). The session keeps its id, its log and its counts, so whoever holds it isn't
     * told anything. A new head that can't be opened leaves the session on the old one, with the reason in the
     * console. A session on a model that stopped keeping texts is closed instead of swapped: its log would go
     * on keeping them. Returns how many sessions were swapped.
     */
    fun reload(name: String, note: String): Int {
        val open = all.filter { it.name == name && !it.closed }
        if (open.isEmpty()) return 0
        val keepTexts = readModule(name)?.second?.keepTexts ?: true
        var swapped = 0
        open.forEach { session ->
            if (session.keepTexts && !keepTexts) {
                logInternal("model $name (#${session.id}): the model keeps no texts any more, so the session on the old head is closed; the next initModel opens the new one")
                session.close()
                return@forEach
            }
            val next = try {
                if (session.bounded) BertOpeners.boundedModule(name) else opener(name)
            } catch (e: Exception) {
                logInternal("model $name (#${session.id}): the new head could not be opened, the session keeps the old one: ${e.message}", LogLevel.ERROR)
                return@forEach
            }
            if (session.swap(next, note)) swapped++
        }
        return swapped
    }

    /**
     * The session of the module exported to AMP/models/intents/<name>. A model has one session at most: the one already
     * open is returned (so a script run again, two scripts, or the page's button don't pile up sessions), else a
     * new one is opened. A text model has one on the CPU and one on the GPU, by the [Engine] in force.
     */
    fun open(name: String): ModelSession = acquire(name).first

    /** The session of the model and whether this call opened it, for a caller that closes only what it opened */
    @Synchronized
    fun acquire(name: String): Pair<ModelSession, Boolean> {
        // A trained head and its encoder run on the CPU
        val gpu = Engine.current.gpu && TextModels.has(name)
        val existing = sessions.values.firstOrNull { it.name == name && it.gpu == gpu && !it.closed }
        if (existing != null) {
            existing.log.add("open", "reused: a model has one session")
            logInternal("initModel: '$name' is already open as session #${existing.id}, that one is used")
            return existing to false
        }
        // What is said to a text model, and what it says, stay out of its log ([LogTexts]). It is no module, so it isn't looked for among them
        val session = if (TextModels.has(name)) ModelSession(ids.incrementAndGet(), name, opener(name), "text model", File(TextModels.folder(name), "sessions.log"), keepTexts = LogTexts.on, gpu = gpu, keepAnswers = LogTexts.on)
            else ModelSession(ids.incrementAndGet(), name, opener(name), keepTexts = readModule(name)?.second?.keepTexts ?: true)
        session.log.add("open", "opened as session #${session.id}")
        sessions[session.id] = session
        return session to true
    }

    /**
     * The session of the intent model [name] with its encoder's weights mapped from a file, and whether this call opened it. One
     * that has them in memory is no such session, and stays open beside it; [acquire] of the name takes either
     */
    @Synchronized
    fun acquireBounded(name: String): Pair<ModelSession, Boolean> {
        sessions.values.firstOrNull { it.name == name && it.bounded && !it.closed }?.let { existing ->
            existing.log.add("open", "reused: a model has one session")
            logInternal("initModelBounded: '$name' is already open as session #${existing.id}, that one is used")
            return existing to false
        }
        val session = ModelSession(ids.incrementAndGet(), name, BertOpeners.boundedModule(name), keepTexts = readModule(name)?.second?.keepTexts ?: true, bounded = true)
        session.log.add("open", "opened as session #${session.id}, bounded")
        sessions[session.id] = session
        return session to true
    }

    /**
     * The session of [key], a model run another way than initModel runs it ("qwen3-0.6b (executorch)"): the open one, or
     * one on what [open] makes. One session a key, as one a model
     */
    fun acquire(key: String, kind: String, logFile: File, open: () -> InteractionModel): Pair<ModelSession, Boolean> {
        synchronized(this) { sessions.values.firstOrNull { it.name == key && !it.closed } }?.let { existing ->
            existing.log.add("open", "reused: a model has one session")
            logInternal("initModelOptimized: '$key' is already open as session #${existing.id}, that one is used")
            return existing to false
        }
        val session = ModelSession(ids.incrementAndGet(), key, open(), kind, logFile, keepTexts = LogTexts.on, keepAnswers = LogTexts.on)
        session.log.add("open", "opened as session #${session.id}")
        synchronized(this) { sessions[session.id] = session }
        return session to true
    }

    fun close(id: Int): Boolean {
        val session = synchronized(this) { sessions[id] } ?: return false
        session.close()
        return true
    }

    /** Closes every model session and every swarm over them */
    @Synchronized
    fun closeAll() {
        ModelGroups.closeAll()
        sessions.values.toList().forEach { it.close() }
    }

    internal fun unregister(session: ModelSession) {
        synchronized(this) { sessions.remove(session.id) }
    }
}
