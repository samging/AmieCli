package org.example.project.sandbox

import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.bert.*
import vektor.*
import org.example.project.components.terminal.window.controller.ResponseDto
import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.envBuilder.*
import org.example.project.getDirectory
import java.io.File
import java.nio.file.Path
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.*

/** What a model of text alone answers when it is asked for more, and what a script's logger says when a thing isn't there */
class PlainModelTest {
    private class Plain(val says: List<String>) : InteractionModel {
        override fun inference(text: String) = says
        override fun getStatus(): Any = "ok"
        override fun close() = Unit
    }

    @Test
    fun `it answers texts and says it has no tensors, pair or tokenizer`() {
        val m = Plain(listOf("on:0.75", "a:b", "off:0.25"))
        assertEquals("on:0.75", m.answer("x"))
        assertEquals("on", m.predict("x"))
        assertEquals(mapOf("on" to 0.75f, "off" to 0.25f), m.scores("x"))
        assertEquals(listOf(Prediction("on", 0.75f), Prediction("a:b", null), Prediction("off", 0.25f)), m.predictions("x"))
        assertTrue(m.can(" RUN ") && !m.can("image"))
        val encoded = Encoded(mapOf("h" to tensorOf(floatArrayOf(1f, 2f), 1, 2)), longArrayOf(1))
        assertEquals("Encoded([1, 2], 1 tokens)", encoded.toString())
        for (asked in listOf<() -> Any?>(
            { m.run(floatArrayOf(1f)) }, { m.run(longArrayOf(1)) }, { m.run(mapOf("a" to 1)) }, { m.encoder }, { m.decoder }, { m.encode("x") }, { m.encode(File("x")) },
            { m.decoderFeeds(encoded, longArrayOf(1)) }, { m.tokens("x") }, { m.text(longArrayOf(1)) },
        )) assertTrue("this model" in assertFailsWith<UnsupportedOperationException> { asked() }.message!!)
        assertNull(m.see(File("x"))); assertNull(m.decoderWithPast); assertNull(m.startToken); assertNull(m.endToken); assertNull(m.preprocessor)
        assertEquals(0, m.startTokens().size)
        assertTrue(m.inputs.isEmpty() && m.outputs.isEmpty())
        assertTrue("text is empty" in assertFailsWith<IllegalStateException> { Plain(emptyList()).predict(" ") }.message!!)
        assertTrue("console lines" in assertFailsWith<IllegalStateException> { Plain(emptyList()).predict("x") }.message!!)
    }

    @Test
    fun `a plugin that isn't there or a broken list of them is said, not thrown`() {
        val said = CopyOnWriteArrayList<String>()
        val before = headlessConsole
        val list = File(getDirectory().toString(), "pluginDir/corePlugins.json")
        val had = list.takeIf { it.isFile }?.readText()
        val script = ModelFixtures.script()
        headlessConsole = { line: ResponseDto -> said += line.message }
        try {
            list.parentFile.mkdirs()
            list.delete()
            script.importPlugin("no-such-plugin.jar")
            assertTrue(said.any { "only the jar is run" in it } && said.any { "no-such-plugin.jar not found" in it }, "$said")
            list.writeText("{ broken")
            script.importPlugin("no-such-plugin.jar")
            assertTrue(said.any { "core plugins not read from" in it }, "$said")
            list.writeText("""{"name":"Core","path":"p","metadata":{"file_size_bytes":1,"encoding":"e","created_at":"c","last_modified_by":"m","tags":[],"checksum":"s"}}""")
            script.importPlugin("no-such-plugin.jar")
            assertTrue("Core" in said, "$said")
            script.validateMetrics(Path.of("a"), Path.of("b"), Path.of("c"))
            assertTrue("validateMetrics" in said)
        } finally {
            headlessConsole = before
            if (had != null) list.writeText(had) else list.delete()
        }
    }
}
