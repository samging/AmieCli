package org.example.project.components.terminal.window.controller.util

import java.io.File
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout
import java.lang.invoke.MethodHandle

/**
 * This process's memory at this instant, read from the kernel each time: nothing is cached and nothing is kept in
 * memory between readings. On macOS `proc_pid_rusage` (one system call, microseconds): the resident set and the
 * physical footprint, which is what Activity Monitor calls Memory and what goes down when a model's native memory
 * (ONNX Runtime, ExecuTorch) is given back. On Linux `/proc/self/status`: VmRSS, and RssAnon as the footprint.
 * Null where neither can be read.
 */
object MemoryNow {
    /** One reading: [residentBytes] and [footprintBytes] (null when the system has no such figure), and the JVM heap in use */
    data class Reading(val atMillis: Long, val residentBytes: Long, val footprintBytes: Long?, val heapUsedBytes: Long)

    private val mac = System.getProperty("os.name").lowercase().contains("mac")
    private val procStatus = File("/proc/self/status")

    // rusage_info_v2: a 16-byte uuid, then 64-bit counters; ri_resident_size is the 7th, ri_phys_footprint the 8th
    private const val RUSAGE_INFO_V2 = 2
    private const val RESIDENT_OFFSET = 16L + 6 * 8
    private const val FOOTPRINT_OFFSET = 16L + 7 * 8
    private const val RUSAGE_SIZE = 512L

    private val rusage: MethodHandle? by lazy {
        if (!mac) return@lazy null
        runCatching {
            val linker = Linker.nativeLinker()
            val symbol = linker.defaultLookup().find("proc_pid_rusage").orElseThrow()
            linker.downcallHandle(symbol, FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS))
        }.getOrNull()
    }

    private val pid = ProcessHandle.current().pid().toInt()

    /**
     * What the process [other], one of this user's, takes: its footprint, which still counts the pages the system
     * compressed or swapped out while it was idle, as the resident set does not. Null when it is gone or the system can't say
     */
    fun footprintOf(other: Long): Long? {
        rusage?.let { handle ->
            Arena.ofConfined().use { arena ->
                val info: MemorySegment = arena.allocate(RUSAGE_SIZE, 8)
                val status = handle.invokeExact(other.toInt(), RUSAGE_INFO_V2, info) as Int
                return if (status == 0) info.get(ValueLayout.JAVA_LONG, FOOTPRINT_OFFSET) else null
            }
        }
        val status = runCatching { File("/proc/$other/status").readText() }.getOrNull() ?: return null
        return SystemStats.parseVmRss(status.replace("VmRSS:", "").replace("RssAnon:", "VmRSS:")) ?: SystemStats.parseVmRss(status)
    }

    /** Now; null when the system can't say */
    fun read(): Reading? {
        val heap = Runtime.getRuntime().let { it.totalMemory() - it.freeMemory() }
        val at = System.currentTimeMillis()
        rusage?.let { handle ->
            Arena.ofConfined().use { arena ->
                val info: MemorySegment = arena.allocate(RUSAGE_SIZE, 8)
                val status = handle.invokeExact(pid, RUSAGE_INFO_V2, info) as Int
                if (status == 0) return Reading(at, info.get(ValueLayout.JAVA_LONG, RESIDENT_OFFSET), info.get(ValueLayout.JAVA_LONG, FOOTPRINT_OFFSET), heap)
            }
        }
        if (procStatus.isFile) {
            val lines = runCatching { procStatus.readLines() }.getOrNull() ?: return null
            fun kb(key: String) = lines.firstOrNull { it.startsWith(key) }?.substringAfter(':')?.trim()?.substringBefore(' ')?.toLongOrNull()?.times(1024)
            val rss = kb("VmRSS:") ?: return null
            return Reading(at, rss, kb("RssAnon:"), heap)
        }
        return null
    }
}
