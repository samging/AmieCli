package org.example.project.components.terminal.window.controller.util

import java.util.Collections
import java.util.IdentityHashMap
import java.util.WeakHashMap

/** A model that has its memory in others, such as its encoder, which several may share: [ModelMemory.bytesOf] counts those, each once */
interface HoldsMemory {
    val holders: List<Any>
}

/**
 * What each model took of this process's memory when it was loaded. The kernel counts memory by process, never by
 * model, so it is read right before and right after a load ([measuring]) and the difference is the model's. Two loads at
 * once can't be told apart: neither is measured then, and what its files weigh stands in ([Took.bytes]).
 */
object ModelMemory {
    /** [measuredBytes] is what the process grew by, null when that couldn't be told; [fileBytes] what its weights are on disk, where they stay when [mapped] */
    data class Took(val measuredBytes: Long?, val fileBytes: Long, val mapped: Boolean = false) {
        /** The best that is known: a load that grew nothing (memory an earlier model left, or mapped weights) measured nothing */
        val bytes: Long get() = measuredBytes ?: fileBytes

        /** What a limit counts: its weights at least, since a load into memory that a closed model left, or a GPU's that reads them later, grows the process by less */
        val counted: Long get() = if (mapped) bytes else maxOf(bytes, fileBytes)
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
    fun remember(model: Any, measuredBytes: Long?, fileBytes: Long, mapped: Boolean = false) {
        taken[model] = Took(measuredBytes, fileBytes, mapped)
    }

    /** What [model] took; null when it wasn't loaded through here */
    @Synchronized
    fun of(model: Any): Took? = taken[model]

    /** What [models] take together ([Took.counted]), one that several of them share counted once; what was never measured, such as a package, counts nothing */
    fun bytesOf(models: Iterable<Any>): Long {
        val seen = Collections.newSetFromMap(IdentityHashMap<Any, Boolean>())
        fun add(model: Any): Long = when {
            !seen.add(model) -> 0
            model is HoldsMemory -> model.holders.sumOf(::add)
            else -> of(model)?.counted ?: 0
        }
        return models.sumOf(::add)
    }

    private val size = Regex("""(\d+(?:\.\d+)?)\s*(MB|GB)""", RegexOption.IGNORE_CASE)

    /** "4 GB" or "512 MB" in bytes, as [bytes] shows them; null for anything else */
    fun parse(text: String): Long? = size.matchEntire(text.trim())?.destructured?.let { (number, unit) ->
        (number.toDouble() * (if (unit.equals("GB", ignoreCase = true)) 1L shl 30 else 1L shl 20)).toLong().takeIf { it > 0 }
    }

    private fun now(): Long? = MemoryNow.read()?.let { it.footprintBytes ?: it.residentBytes }
}
