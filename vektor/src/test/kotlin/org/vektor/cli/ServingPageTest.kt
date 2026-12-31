package org.vektor.cli

import org.example.project.components.terminal.window.controller.runtime.Served
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The Serving page: what each thing answering offers, as the keys choose it */
class ServingPageTest {
    private val closed = mutableListOf<Act.Close>()
    private val found = listOf(
        ServedCommand.Found(Served.Entry(Served.MODEL, "maid", "maid", "http://127.0.0.1:8765/models/maid/predict", takes = listOf("text"), requests = 2), 7, "vektor run a.kts"),
        ServedCommand.Found(Served.Entry(Served.ADAPTER, "app", "dummy", "http://127.0.0.1:8770/adapters/app/predict", kept = listOf("maid"), locked = true), 8, "vektor adapter serve app"),
        ServedCommand.Found(Served.Entry(Served.GRAPH, "model.onnx", "/m/maid/model.onnx", "http://localhost:8080/"), 9, "vektor onnx view"),
        ServedCommand.Found(Served.Entry(Served.ADAPTER, "old", "maid", "http://127.0.0.1:8770/adapters/old/predict"), null, "", running = false),
    )
    private val page = ServingPage.page(found)
    private val home = Home(listOf(page)) { closed += it }

    private fun choose(row: Int, label: String): Act? {
        home.open(ServingPage.TITLE)
        repeat(found.size) { home.press(Key.Named.UP) }
        repeat(row) { home.press(Key.Named.DOWN) }
        home.press(Key.Named.ENTER)
        repeat(page.items[row].choices.indexOfFirst { it.label == label }.also { assertTrue(it >= 0, "$label in $row") }) { home.press(Key.Named.DOWN) }
        return home.press(Key.Named.ENTER)
    }

    @Test
    fun `the graph, the change of model and the stop`() {
        assertEquals(Act.Command("onnx view maid"), choose(0, "Graph"))
        assertEquals(Act.Command("adapter use app"), choose(1, "Change model"))
        assertEquals(Act.Command("served graph 9:graph:model.onnx"), choose(2, "Open"))
        assertNull(choose(1, "Stop"))
        assertEquals(Act.Close(8, "served:adapter:app", "app"), closed.single())
    }

    @Test
    fun `an adapter that isn't running can be started and not stopped`() {
        assertEquals(Act.Command("adapter serve old"), choose(3, "Start"))
        assertTrue(page.items[3].choices.none { it.label == "Stop" })
        assertEquals(3, page.count)
    }

    @Test
    fun `it draws at every size`() {
        home.open(ServingPage.TITLE)
        for (width in listOf(60, 96, 200)) assertTrue(home.draw(width, 30).plain().any { "app" in it && "dummy" in it }, "$width")
    }
}
