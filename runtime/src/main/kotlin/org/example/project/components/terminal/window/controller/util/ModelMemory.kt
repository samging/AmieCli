package org.example.project.components.terminal.window.controller.util

import java.util.WeakHashMap

/**
 * What each model took of this process's memory when it was loaded. The kernel counts memory by process, never by
 * model, so it is read right before and right after a load ([measuring]) and the difference is the model's. Two loads at
 * once can't be told apart: neither is measured then, and what its files weigh stands in ([Took.bytes]).
 */
object ModelMemory {
    /** [measuredBytes] is what the process grew by, null when that couldn't be told; [fileBytes] what its weights are on disk */
    data class Took(val measuredBytes: Long?, val fileBytes: Long) {
        /** The best that is known: a load that grew nothing (memory an earlier model left, or mapped weights) measured nothing */
        val bytes: Long get() = measuredBytes ?: fileBytes
    }

    // By the open model, which goes from here with it
    private val taken = WeakHashMap<Any, Took>()
    private var loading = 0
    private var begun = 0L

    /** Runs [load]; what it gave, and how much the process grew, null when another load overlapped it or it didn't grow */
    fun <T> measuring(load: () -> T): Pair<T, Long?> {
        val (first, mine) = synchronized(this) { (loading++ == 0) to ++begun }
        val before = now()
        var after: Long? = null
        var alone = false
        val loaded = try {
            load().also { after = now() }
        } finally {
            synchronized(this) { loading--; alone = first && begun == mine }
        }
        val grew = after?.let { a -> before?.let { a - it } }
        return loaded to grew?.takeIf { alone && it > 0 }
    }

    @Synchronized
    fun remember(model: Any, measuredBytes: Long?, fileBytes: Long) {
        taken[model] = Took(measuredBytes, fileBytes)
    }

    /** What [model] took; null when it wasn't loaded through here */
    @Synchronized
    fun of(model: Any): Took? = taken[model]

    private fun now(): Long? = MemoryNow.read()?.let { it.footprintBytes ?: it.residentBytes }
}
