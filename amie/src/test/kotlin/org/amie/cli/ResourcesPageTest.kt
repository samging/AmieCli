package org.amie.cli

import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.util.SystemStats
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** The Resources page: the pool's total, and each model under the process that loaded it */
class ResourcesPageTest {
    private val mb = 1L shl 20
    private fun process(pid: Long, models: List<LiveSessions.Model>?) = LiveSessions.Process(pid, "p$pid", "2026-01-01T00:00:00Z", emptyList(), models)
    private val encoder = LiveSessions.Model("ort:1", "bge", "encoder", 300 * mb, true, 400 * mb, 4, 0, 40, listOf("intent model a", "intent model b"))
    private val head = LiveSessions.Model("ort:2", "a", "model", 100 * mb, false, 100 * mb)

    @Test
    fun `each model stands under its process and the pool adds them up`() {
        val stats = SystemStats.read()
        val items = HomePages.resources(stats, process(1, listOf(encoder)), listOf(process(2, listOf(head)), process(3, null))).items
        assertEquals(listOf("pool", "own", "usage:1:ort:1", "process:2", "usage:2:ort:2", "process:3"), items.map { it.key }.dropWhile { it != "pool" })
        val pool = items.single { it.key == "pool" }
        assertEquals("~400.0 MB · 2 loaded", pool.note)
        assertEquals("1 of an earlier amie", pool.details.toMap()["Not counted"])
        val said = items.single { it.key == "usage:1:ort:1" }.details.toMap()
        assertEquals("75% of what the models take", said["Share"])
        assertEquals("40 ms, 10.0 ms a run", said["Run time"])
        assertEquals("intent model a, intent model b", said["Used by"])
        assertTrue(items.single { it.key == "usage:2:ort:2" }.note.startsWith("~"))
    }

    @Test
    fun `with nothing loaded it says so`() {
        val items = HomePages.resources(SystemStats.read(), process(1, emptyList()), emptyList()).items
        assertEquals("no model loaded", items.single { it.key == "pool" }.note)
    }
}
