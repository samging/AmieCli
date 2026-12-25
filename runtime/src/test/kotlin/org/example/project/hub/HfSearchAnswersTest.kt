package org.example.project.hub

import kotlinx.coroutines.*
import org.example.project.components.terminal.window.controller.huggingFace.*
import org.example.project.components.terminal.window.controller.envBuilder.MavenCentral
import org.example.project.components.terminal.window.controller.envBuilder.MavenHit
import com.sun.net.httpserver.HttpServer
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.*

/** The names a script gives a search, what the Hub's answer is read as, and how a search is asked and gone on with */
class HfSearchAnswersTest {
    @Test
    fun `a format is found by its key, its label and its aliases`() {
        assertSame(HfSearchFormat.AnyFormat, HfSearchFormat.fromScriptName(" ALL "))
        assertSame(HfSearchFormat.AnyFormat, HfSearchFormat.fromScriptName(""))
        assertSame(HfSearchFormat.AllSupported, HfSearchFormat.fromScriptName("runnable"))
        HfFormat.allFormats.forEach { f ->
            val single = HfSearchFormat.fromScriptName(f.key)!!
            assertEquals(f.label, single.label)
            assertEquals(f.key, single.key)
            f.aliases.forEach { assertNotNull(HfSearchFormat.fromScriptName(it), it) }
        }
        assertNull(HfSearchFormat.fromScriptName("cobol"))
        assertEquals(listOf(""), HfSearchFormat.AnyFormat.hubTags)
        assertTrue(HfSearchFormat.AllSupported.hubTags.isNotEmpty())
    }

    @Test
    fun `a task is found by its tag, its label and its aliases`() {
        assertEquals(HfSearchKind.TOKEN_CLASSIFICATION, HfSearchKind.fromTaskName("NER"))
        assertEquals(HfSearchKind.TEXT_TO_SPEECH, HfSearchKind.fromTaskName("text to_speech"))
        assertEquals(HfSearchKind.ANY, HfSearchKind.fromTaskName(""))
        assertNull(HfSearchKind.fromTaskName("cooking"))
        assertEquals("Speech recognition", HfSearchKind.labelForPipelineTag("automatic-speech-recognition"))
        assertEquals("Depth estimation", HfSearchKind.labelForPipelineTag("depth-estimation"))
        assertNull(HfSearchKind.labelForPipelineTag(null))
    }

    private val answer = """[
        {"id":"a/one","pipeline_tag":"text-classification","downloads":1500,"likes":3,"siblings":[{"rfilename":"model.onnx"},{"rfilename":"config.json"},7],"safetensors":{"total":2500000}},
        {"modelId":"b/two","downloads":5,"tags":["onnx",3]},
        {"id":"c/none","downloads":"many","siblings":[{"rfilename":"README.md"}],"gguf":{"total":7000000000}},
        {"downloads":3}, 7, null]"""

    @Test
    fun `the Hub's list is read, and what isn't a model is passed over`() {
        val found = HfSearchJson.results(answer)
        assertEquals(listOf("a/one", "b/two", "c/none"), found.map { it.id })
        assertEquals(listOf(true, false, true), found.map { it.filesKnown })
        assertEquals(listOf(2_500_000L, null, 7_000_000_000L), found.map { it.parameters })
        assertEquals(0, found[2].downloads)
        assertTrue(found[0].formats.isNotEmpty() && found[2].formats.isEmpty())
        assertEquals("Text classification · 2.5M parameters · 1.5K downloads · 3 likes · " + found[0].formats.joinToString { it.shown }, HuggingFaceScript.describe(found[0]))
        assertTrue(HuggingFaceScript.describe(found[1]).endsWith("Check the files"))
        assertEquals("2.0M", HuggingFaceScript.count(2_000_000))
        for (bad in listOf("{}", "<html>", "")) assertEquals(HfProblem.SERVER, assertFailsWith<HfException> { HfSearchJson.results(bad) }.problem)
    }

    @Test
    fun `pages are put together once each, the most downloaded first, and narrowed`() {
        val found = HfSearchJson.results(answer)
        assertEquals(listOf("a/one", "b/two", "c/none"), HfSearchJson.merge(listOf(found, found), HfSearchFormat.AnyFormat).map { it.id }.plus("c/none").distinct())
        assertEquals(listOf("a/one"), HfSearchJson.merge(listOf(found), HfSearchFormat.AllSupported, HfSize(0, 3_000_000)).map { it.id })
        val onnx = HfSearchFormat.fromScriptName("onnx")!!
        assertTrue(onnx.keeps(found[0]) && !onnx.keeps(found[2]))
        assertFalse(HfSearchPage(found).more)
    }

    private fun until(what: String, done: () -> Boolean) {
        val end = System.nanoTime() + 5_000_000_000
        while (!done()) { assertTrue(System.nanoTime() < end, what); Thread.sleep(5) }
    }

    @Test
    fun `only the last search typed is asked, and more goes on from its cursors`() = runBlocking<Unit> {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val asked = CopyOnWriteArrayList<String>()
        val rows = HfSearchJson.results(answer)
        val runner = HfSearchRunner(scope, debounceMs = 60) { text, _, _, from ->
            asked += text + (from ?: "")
            when {
                text == "hub" -> throw HfException(HfProblem.SERVER, "the Hub is down")
                text == "bug" -> throw IllegalStateException()
                from == null -> HfSearchPage(rows.take(1), mapOf("onnx" to "next"))
                else -> HfSearchPage(rows)
            }
        }
        listOf("b", "be", "bert").forEach { runner.ask(it, HfSearchFormat.AnyFormat) }
        assertTrue(runner.current.value.searching)
        runner.more()
        until("the search answers") { runner.current.value.answered }
        assertEquals(listOf("bert"), asked.toList())
        assertTrue(runner.current.value.more)
        runner.more()
        until("the next page comes") { !runner.current.value.searching && !runner.current.value.more }
        assertEquals(listOf("a/one", "b/two", "c/none"), runner.current.value.results.map { it.id })
        runner.ask("hub", HfSearchFormat.AnyFormat)
        until("the problem is said") { runner.current.value.problem == "the Hub is down" }
        runner.ask("bug", HfSearchFormat.AnyFormat)
        until("another failure too") { runner.current.value.problem == "The search stopped: IllegalStateException" }
        scope.cancel()
    }

    @Test
    fun `a script's search says what it found, and refuses what it can't ask`() {
        val before = HfImports.base
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            createContext("/") { e -> val body = (if ("nothing" in e.requestURI.query.orEmpty()) "[]" else answer).toByteArray(); e.sendResponseHeaders(200, body.size.toLong()); e.responseBody.use { it.write(body) } }
            start()
        }
        try {
            HfImports.base = "http://127.0.0.1:${server.address.port}"
            val said = mutableListOf<String>()
            val script = HuggingFaceScript { said += it }
            assertTrue("a/one" in script.search("bert", limit = 2))
            assertTrue(said.any { it.startsWith("a/one · ") })
            assertEquals(emptyList(), script.search("nothing", task = "ner"))
            assertTrue("nothing on Hugging Face matches" in said.last() && "token classification" in said.last())
            assertTrue("size is" in assertFailsWith<HfException> { script.search("x", size = "huge") }.message!!)
            assertTrue("format is" in assertFailsWith<HfException> { script.search("x", format = "cobol") }.message!!)
            assertTrue("task is" in assertFailsWith<HfException> { script.search("x", task = "cooking") }.message!!)
        } finally {
            HfImports.base = before
            server.stop(0)
        }
    }

    @Test
    fun `an address of the Hub is read, and any other says why not`() {
        assertEquals(HfRef("a/b", "main", "onnx/model.onnx", true), HfRef.parse("https://huggingface.co/a/b/blob/main/onnx/model.onnx"))
        assertEquals(HfRef("a/b", "v1", "onnx", false), HfRef.parse("hf.co/a/b/tree/v1/onnx/"))
        assertEquals("b", HfRef.parse("https://huggingface.co/models/a/b").defaultName)
        val refused = mapOf("" to "write owner/name", "a/b/c" to "write owner/name", "a/.." to "write owner/name", "https://example.com/a/b" to "not a huggingface.co", "https://huggingface.co" to "names no model",
            "https://huggingface.co/datasets/a/b" to "dataset", "https://huggingface.co/spaces/a/b" to "Space", "https://huggingface.co/a/b/wiki/x" to "can't be read",
            "https://huggingface.co/a/b/tree" to "no revision", "https://huggingface.co/a/b/blob/main/../x" to "goes up a folder", "https://hugging face.co/a" to "can't be read")
        refused.forEach { (address, why) -> assertTrue(why in assertFailsWith<HfException>(address) { HfRef.parse(address) }.message!!, address) }
        assertEquals("model", HfRef.localName("..--"))
        assertEquals("a-b", HfRef.localName("a / b"))
    }

    @Test
    fun `a Maven notation has three parts`() {
        assertEquals(Triple("g", "a", "1"), MavenCentral.parse(" g : a : 1 "))
        listOf("g:a", "g::1", "", "a:b:c:d").forEach { assertNull(MavenCentral.parse(it), it) }
        assertEquals("https://central.sonatype.com/artifact/g/a/1", MavenCentral.page("g:a:1"))
        val hit = MavenHit("g", "a", "1", "jar", null)
        assertEquals("g:a:1" to MavenCentral.page("g:a:1"), hit.coordinate to hit.page)
        assertEquals(emptyList(), MavenCentral.search("  "))
    }
}
