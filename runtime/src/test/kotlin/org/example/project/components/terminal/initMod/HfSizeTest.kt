package org.example.project.components.terminal.initMod

import io.ktor.client.HttpClient
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.huggingFace.HfSearchFormat
import org.example.project.components.terminal.window.controller.huggingFace.HfSearchJson
import org.example.project.components.terminal.window.controller.huggingFace.HfSize
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class HfSizeTest {
    @Test
    fun aSizeIsAMaximumARangeOrAMinimum() {
        assertEquals(HfSize(0, 1_000_000_000), HfSize.parse("1B"))
        assertEquals(HfSize(100_000_000, 1_500_000_000), HfSize.parse("100m-1.5b"))
        assertEquals(HfSize(7_000_000_000, Long.MAX_VALUE), HfSize.parse("7B-"))
        assertEquals("min:0,max:1000000000", HfSize.parse("1B")!!.query)
        assertEquals("min:7000000000", HfSize.parse("7B-")!!.query)
        listOf("big", "2B-1B", "-", "1X", "").forEach { assertNull(HfSize.parse(it), it) }
        assertEquals("137M", HfSize.count(137_022_720))
        assertEquals("1.5B", HfSize.count(1_543_714_304))
    }

    @Test
    fun aSearchWithASizeAsksTheHubForTheCountsAndKeepsOnlyWhatFits() {
        val hub = HfHub(HttpClient())
        val url = hub.searchUrl("qwen", HfSearchFormat.NO_FILTER, size = HfSize.parse("1B"))
        assertTrue("num_parameters=min%3A0%2Cmax%3A1000000000" in url && "expand%5B%5D=safetensors" in url && "full=true" !in url, url)
        assertTrue("full=true" in hub.searchUrl("qwen", HfSearchFormat.NO_FILTER), "without a size the search is as it was")
        val rows = HfSearchJson.results("""[
            {"id":"a/small","downloads":5,"safetensors":{"total":494032768},"siblings":[{"rfilename":"model.onnx"}]},
            {"id":"a/gguf","downloads":4,"gguf":{"total":800000000},"siblings":[{"rfilename":"model-q4.gguf"}]},
            {"id":"a/big","downloads":3,"safetensors":{"total":7000000000},"siblings":[]},
            {"id":"a/unknown","downloads":2,"siblings":[]}
        ]""")
        assertEquals(494032768L, rows.first().parameters)
        val kept = HfSearchJson.merge(listOf(rows), HfSearchFormat.AnyFormat, HfSize.parse("1B"))
        assertEquals(listOf("a/small", "a/gguf"), kept.map { it.id }, "past the size or of no known count is left out")
        assertFalse(HfSize.parse("1B")!!.keeps(null))
    }
}
