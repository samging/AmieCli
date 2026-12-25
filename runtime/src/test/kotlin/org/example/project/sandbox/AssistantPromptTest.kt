package org.example.project.sandbox

import kotlinx.serialization.json.*
import org.example.project.components.terminal.window.controller.sandbox.*
import org.example.project.components.terminal.window.controller.util.*
import org.example.project.components.terminal.window.controller.script.*
import java.io.File
import java.nio.file.Files
import java.time.Instant
import java.time.ZoneId
import java.time.ZoneOffset
import kotlin.test.*

/** What handleBy sends a text model, what it says when none can answer, and the sandbox's own lines and records */
class AssistantPromptTest {
    private class Fake(private val names: List<String>, private val refuse: String? = null) : ScriptAnswerer {
        var system = ""
        var asked: Question? = null
        override fun models() = names
        override fun isOpen(model: String) = false
        override fun open(model: String) {}
        override fun answer(model: String, system: String, question: Question): String {
            refuse?.let { throw NotOpened(it) }
            this.system = system
            asked = question
            return "  $model says: fix line 2  "
        }
        override fun close() {}
    }

    private val before = ErrorHelp.answerer
    @AfterTest fun restore() { ErrorHelp.answerer = before }

    @Test
    fun `the prompt carries the script with its line numbers, the env, the models and the last errors`() {
        val text = AssistantPrompt.system(ScriptContext("val a = 1\nlog(b)", "nlp", listOf("com.google.code.gson:gson:2.11.0"), emptyList(), listOf("lights"), listOf("qwen"), emptyList(),
            (1..15).map { "error $it" }))
        listOf("1| val a = 1", "2| log(b)", "Env 'nlp'", "gson:2.11.0", "Model groups: none", "intent lights; text qwen", "error 15", "error 6").forEach { assertTrue(it in text, "$it in\n$text") }
        assertFalse("error 5\n" in text, "only the last ten errors")
    }

    @Test
    fun `an empty script and no error are said, and a long script is cut`() {
        val empty = AssistantPrompt.system(ScriptContext("  ", "default"))
        assertTrue("main.kts is empty." in empty && "There is no error." in empty && "initMod can open: none" in empty)
        val long = AssistantPrompt.system(ScriptContext((1..2_000).joinToString("\n") { "log($it)" }, "default"))
        assertTrue("more lines)" in long)
        assertTrue(long.length < AssistantPrompt.SCRIPT_CHARS + AssistantPrompt.API_CHARS + 4_000, "${long.length}")
    }

    @Test
    fun `the api lines stay within their room and keep what the script uses`() {
        val lines = AssistantPrompt.apiLines(SandboxApi.entries, "fineTune(x)")
        assertTrue(lines.sumOf { it.length + 1 } <= AssistantPrompt.API_CHARS)
        assertTrue(lines.any { "fineTune(" in it })
        assertTrue(lines.last().startsWith("More, by name:"), lines.last())
        assertTrue(SandboxApi.entries.map(AssistantPrompt::apiLine).all { it.length <= 400 && " - " in it })
    }

    @Test
    fun `a question about one error and about several, as the request a model gets`() {
        val one = AssistantPrompt.error("boom " + "word ".repeat(200))
        assertTrue("this error" in one.text && one.text.endsWith("…") && one.text.length < 700)
        val many = AssistantPrompt.errors((1..12).map { "e$it" })
        assertTrue("these error lines" in many.text && "e12" in many.text && "e2\n" !in many.text)
        val body = Json.parseToJsonElement(AssistantPrompt.request("sys \"quoted\"", many)).jsonObject
        assertEquals(listOf("system", "user"), body.getValue("messages").jsonArray.map { it.jsonObject.getValue("role").jsonPrimitive.content })
        assertEquals("sys \"quoted\"", body.getValue("messages").jsonArray[0].jsonObject.getValue("content").jsonPrimitive.content)
        assertEquals(256, body.getValue("max_tokens").jsonPrimitive.int)
    }

    @Test
    fun `an error is explained by the first model there is, or by none`() {
        val fake = Fake(listOf("tiny"))
        ErrorHelp.answerer = fake
        assertEquals("tiny", ErrorHelp.model())
        assertFalse(ErrorHelp.isOpen("tiny"))
        assertEquals("tiny says: fix line 2", ErrorHelp.ask("tiny", listOf("Unresolved reference 'b'"), "log(b)"))
        assertTrue("1| log(b)" in fake.system && "Unresolved reference 'b'" in fake.asked!!.text)
        ErrorHelp.answerer = Fake(emptyList())
        assertNull(ErrorHelp.model())
    }

    @Test
    fun `an error is described by its type, message and place in the script`() {
        assertTrue(ErrorHelp.describe(IllegalStateException("bad")).startsWith("IllegalStateException: bad"))
        assertEquals("RuntimeException", ErrorHelp.describe(RuntimeException()))
        val placed = IllegalArgumentException("x").apply { stackTrace = arrayOf(StackTraceElement("Main", "<init>", "main.kts", 7)) }
        assertEquals("IllegalArgumentException: x (at main.kts:7)", ErrorHelp.describe(placed))
    }

    @Test
    fun `a model is refused when the machine has too little memory for it, after looking again`() {
        val looks = mutableListOf<Boolean>()
        fun free(machine: Long?) = { settled: Boolean -> looks += settled; FreeMemory(1L shl 30, machine) }
        assertNull(memoryShort("m", 1000, free(null)))
        assertNull(memoryShort("m", 1000, free(8L shl 30)))
        val said = memoryShort("m", 4L shl 30, free(1L shl 30))
        assertTrue(said!!.startsWith("Not opened:") && "m needs about" in said)
        assertEquals(listOf(false, false, false, true), looks)
        val dir = Files.createTempDirectory("weights").toFile()
        listOf("a.onnx" to 3, "a.onnx.data" to 5, "notes.txt" to 9).forEach { (n, size) -> File(dir, n).writeBytes(ByteArray(size)) }
        assertEquals(8, weightBytes(dir))
        assertEquals(0, weightBytes(File(dir, "gone")))
        dir.deleteRecursively()
    }

    @Test
    fun `a text model that isn't there is not opened`() {
        LocalTextModel.close()
        assertFalse(LocalTextModel.isOpen("nothing"))
        assertTrue("no text model 'nothing'" in assertFailsWith<NotOpened> { LocalTextModel.open("nothing") }.message!!)
        assertFalse("nothing" in LocalTextModel.models())
    }

    @Test
    fun `the runs of the sandbox are kept, the newest first, and a damaged line is passed over`() {
        SandboxRuns.file().delete()
        assertEquals(emptyList(), SandboxRuns.read())
        repeat(SandboxRuns.KEEP + 5) { SandboxRuns.add(SandboxRun("2026-01-02T03:04:05Z", it.toLong(), ok = true)) }
        assertEquals(SandboxRuns.KEEP, SandboxRuns.read().size)
        assertEquals(SandboxRuns.KEEP + 4L, SandboxRuns.read().first().millis)
        SandboxRuns.file().appendText("{ not json\n\n")
        assertEquals(SandboxRuns.KEEP, SandboxRuns.read().size)
        val run = SandboxRuns.read().first()
        assertEquals("03:04:05", SandboxRuns.began(run, Instant.parse("2026-01-02T20:00:00Z"), ZoneOffset.UTC))
        assertEquals("2026-01-02 03:04", SandboxRuns.began(run, Instant.parse("2026-01-03T20:00:00Z"), ZoneOffset.UTC))
        assertEquals("long ago", SandboxRuns.began(run.copy(at = "long ago")))
        assertTrue(SandboxRuns.took(run.copy(millis = 1500)).isNotBlank())
        SandboxRuns.file().delete()
    }

    @Test
    fun `the welcome names the version, the day it was built and the system`() {
        val text = sandboxWelcome("1.2", Instant.parse("2026-01-02T03:04:05Z"), "25.0.1", "Mac OS X", ZoneId.of("UTC"))
        assertTrue(text.startsWith("Amie pilot 1.2 (default, Jan  2 2026, 03:04:05)") && "JDK 25.0.1] on darwin" in text, text)
        assertTrue("(default)" in sandboxWelcome("dev", null, "25", "Linux"))
        assertEquals(listOf("darwin", "win32", "linux", "freebsd"), listOf("Darwin", "Windows 11", "Linux", "Free BSD").map(::platform))
    }

    @Test
    fun `a line of the script's input is given to the one waiting, and the end is null`() {
        assertFalse(ScriptInput.give("nobody waits"))
        val got = java.util.concurrent.CopyOnWriteArrayList<String?>()
        val reader = Thread { repeat(2) { got += ScriptInput.next() } }.apply { start() }
        fun hand(give: () -> Boolean) { val until = System.nanoTime() + 5_000_000_000; while (!give()) { check(System.nanoTime() < until); Thread.sleep(5) } }
        hand { ScriptInput.give("one") }
        hand { ScriptInput.end() }
        reader.join(5_000)
        assertEquals(listOf("one", null), got.toList())
        var stopped: Throwable? = null
        val waiting = Thread { stopped = runCatching { ScriptInput.next() }.exceptionOrNull() }.apply { start() }
        while (!ScriptInput.waiting.value) Thread.sleep(5)
        waiting.interrupt()
        waiting.join(5_000)
        assertTrue(stopped is java.util.concurrent.CancellationException, "$stopped")
        assertFalse(ScriptInput.waiting.value)
    }
}
