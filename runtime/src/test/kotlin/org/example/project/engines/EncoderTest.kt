package org.example.project.engines

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.example.project.components.terminal.window.controller.modelLoaders.bert.*
import vektor.*
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.metrics.ModelRequirements
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.runtime.*
import org.example.project.text.TinyOnnx
import org.example.project.text.TinyOnnx.Companion.put
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.CancellationException
import kotlin.test.*

/** Intent models on an encoder that is a real ONNX file of seven words: trained, opened, shared and given back */
class EncoderTest {
    private val dir = Files.createTempDirectory("encoder").toFile()
    private val name = "words-${System.nanoTime()}"
    private val encoder = File(dir, "tiny-bert").apply {
        put("model.onnx", TinyOnnx.encoder(width = 7, types = true))
        put("tokenizer.json", TinyOnnx.tokenizer())
        put("config.json", """{"hidden_size": 7}""")
    }
    private val rows = (1..20).flatMap { listOf(LabeledText("one two " + "one ".repeat(it), "low"), LabeledText("three four " + "four ".repeat(it), "high")) }

    @AfterTest fun clean() {
        SharedModels.closeAll()
        ModelSessions.closeAll()
        if (moduleExists(name)) deleteModule(name)
        dir.deleteRecursively()
        assertTrue(SharedEncoders.loaded.none { dir.name in it.path }, "the encoder is still loaded")
        assertTrue(OrtSessions.all.none { "tiny-bert" in it.name || name in it.name }, "a session was left open")
    }

    private fun build() = assertNotNull(buildClassifier(rows, name, encoder = encoder.path, options = BuildOptions(candidates = listOf(Architecture(hidden = emptyList(), epochs = 60)), cacheEmbeddings = false)))

    @Test
    fun `a model is trained on the encoder, opened and asked, and one encoder serves two`() {
        build()
        val vektor = ModelFixtures.script()
        vektor.initModel(name).use { m ->
            assertEquals("low", m.predict("one one two"))
            assertEquals("high", m.predict("four three"))
            assertEquals(setOf("low", "high"), m.scores("one").keys)
            assertEquals(emptyList(), m.inference("  "))
            assertEquals(1, SharedEncoders.loaded.count { "tiny-bert" in it.path })
            vektor.sessionMod(name).use { s ->
                assertEquals(2, SharedEncoders.loadedOn(encoder.path)!!.holders)
                assertEquals("high", s.predict("four"))
            }
            assertEquals(1, SharedEncoders.loadedOn(encoder.path)!!.holders)
            // The encoder is terminated from outside: the next text opens it again
            OrtSessions.find("bert:tiny-bert").forEach { it.cancel() }
            assertNull(SharedEncoders.loadedOn(encoder.path))
            assertEquals("low", m.predict("two"))
        }
        assertNull(SharedEncoders.loadedOn(encoder.path))
    }

    private fun packed() = File(ModelFolders.amp.root, ".packed").listFiles { f -> f.name.startsWith(".tiny-bert-") }.orEmpty().toList()

    /** Wide enough for its weights to go in the file beside the graph */
    @Test
    fun `a built model is opened bounded, its encoder mapped from a file, and answers the same`() {
        encoder.put("model.onnx", TinyOnnx.encoder(width = 600, types = true))
        encoder.put("config.json", """{"hidden_size": 600}""")
        build()
        val vektor = ModelFixtures.script()
        try {
            assertTrue("initModelBounded(" in assertFailsWith<ModelNotCheckedException> { vektor.openModelBounded(name) }.message!!)
            assertEquals(0, packed().size, "a refused model is not packed")
            assertTrue("takes no inputShape" in assertFailsWith<IllegalArgumentException> { vektor.initModelBounded(name, sequenceLength = 64) }.message!!)
            val texts = listOf("one one two", "four three", "two")
            val inMemory = vektor.initModel(name)
            val bounded = vektor.initModelBounded(name)
            assertNotSame(inMemory, bounded, "one with its weights in memory is never given for a bounded one")
            texts.forEach { assertEquals(inMemory.scores(it), bounded.scores(it), it) }
            val files = packed()
            assertEquals(2, files.size, files.toString())
            assertTrue(files.single { it.extension == "data" }.length() > 4 * 600, "its weights are beside the graph")
            val session = OrtSessions.find("bert:tiny-bert").single { ".packed" in it.path }
            assertSame(bounded, vektor.initModelBounded(name))
            inMemory.close()
            // Whoever doesn't ask for it takes the open one; cancelled, it is opened bounded again; a new head keeps it
            assertSame(bounded, vektor.initModel(name))
            session.cancel()
            assertEquals("low", bounded.predict("one"))
            ModelSessions.reload(name, "a new head")
            assertEquals("high", bounded.predict("four"))
            assertTrue(OrtSessions.find("bert:tiny-bert").all { ".packed" in it.path })
            bounded.close()
            assertNull(SharedEncoders.loadedOn(encoder.path))
            val written = files.map { it.lastModified() }
            vektor.openModelBounded(name).use { assertEquals("high", it.predict("three")) }
            vektor.initModelBoundedForce(name).use { assertEquals("high", it.predict("three")) }
            assertEquals(written, files.map { it.lastModified() }, "written once")
            // Another encoder is packed anew and the old file goes
            File(encoder, "model.onnx").setLastModified(1_000_000_000_000)
            vektor.initModelBounded(name).use { assertEquals("low", it.predict("one")) }
            assertEquals(2, packed().size)
            assertTrue(packed().none { it in files })
        } finally {
            ModelSessions.closeAll()
            packed().forEach { it.deleteRecursively() }
        }
    }

    @Test
    fun `texts of many lengths are embedded together as they are one by one`() {
        val texts = (1..70).map { "one two three four".split(' ').take(1 + it % 4).joinToString(" ") }
        val seen = mutableListOf<Int>()
        val together = embedTexts(texts, encoder.path) { done, _ -> seen += done }
        assertEquals((1..70).toList(), seen)
        val one = SharedEncoders.use(encoder.path) { e -> texts.map { e.hiddenStates(listOf(it)).single() } }
        texts.indices.forEach { i -> assertTrue(together[i].single().contentDeepEquals(one[i]), texts[i]) }
        assertFailsWith<IllegalArgumentException> { embedTexts(listOf("one", ""), encoder.path) }
        assertFailsWith<CancellationException> {
            embedTexts(texts, encoder.path) { done, _ -> if (done == 3) OrtSessions.find("bert:tiny-bert").forEach { it.cancel() } }
        }
    }

    @Test
    fun `an encoder answers tags, keeps its last hidden state, and closes once`() {
        val e = BertOnnxModel(encoder.path)
        assertNull(e.getContextTensor())
        assertEquals(2, e.sayHello("one two").size)
        assertEquals(listOf(2L, 3L), e.lastTokenIds.toList())
        assertEquals(listOf(1L, 2L, 7L), e.getContextTensor()!!.info.shape.toList())
        assertEquals(1, e.outputTensor.size)
        assertEquals(emptyList(), e.sayHello(""))
        assertNull(e.getContextTensor())
        assertNotNull(e.metadata())
        assertEquals(emptyList(), e.hiddenStatesOf(emptyList()))
        assertFailsWith<IllegalArgumentException> { e.hiddenStates(listOf("")) }
        e.close()
        e.close()
        assertFailsWith<IllegalStateException> { e.sayHello("one") }
    }

    /** The session was open before the tokenizer was read, and nobody had the encoder to close it */
    @Test
    fun `an encoder without its tokenizer leaves no session open`() {
        File(encoder, "tokenizer.json").delete()
        repeat(3) { assertFails { SharedEncoders.acquire(encoder.path) } }
        assertEquals(0, OrtSessions.all.count { "tiny-bert" in it.name })
        assertTrue(Regex("couldn't load bge \\(1(\\.0)? KB on disk\\): boom").containsMatchIn(SharedEncoders.loadFailure("bge", 1024, IllegalStateException("boom"), null)))
    }

    @Test
    fun `what a model needs is checked one by one`() {
        build()
        val (at, manifest) = readModule(name)!!
        assertEquals(emptyList(), ModelRequirements.blockers(at, manifest))
        val taken = ServerSocket(0, 1, java.net.InetAddress.getByName("127.0.0.1"))
        val all = taken.use { ModelRequirements.check(at, manifest, ServingSettings(port = it.localPort), listening = false) }
        assertEquals(setOf("Encoder", "Encoder model", "Tokenizer", "Hidden size", "Head", "Shape", "Labels", "ONNX Runtime", "Java", "Memory", "Port", "Files"), all.map { it.name }.toSet())
        assertTrue("taken by" in all.single { it.name == "Port" }.detail)
        assertTrue("is listening" in ModelRequirements.check(at, manifest, ServingSettings(), listening = true).single { it.name == "Port" }.detail)
        fun blocked() = ModelRequirements.blockers(at, manifest).map { it.name }
        encoder.put("config.json", """{"hidden_size": 9}""")
        assertEquals(listOf("Hidden size"), blocked())
        encoder.put("config.json", "{}")
        assertEquals(emptyList(), blocked())
        File(encoder, "config.json").delete(); File(encoder, "tokenizer.json").delete(); File(encoder, "model.onnx").delete()
        assertEquals(listOf("Encoder model", "Tokenizer", "Encoder config"), blocked())
        assertTrue("can't run" in assertFailsWith<IllegalStateException> { ModelFixtures.script().initModel(name) }.message!!)
        encoder.deleteRecursively()
        assertEquals(listOf("Encoder"), blocked())
    }

    @Test
    fun `a snapshot is shared by who takes it and closed by the last, or by its number`() {
        build()
        val a = SharedModels.take(name)
        val b = SharedModels.take(" $name ")
        val snapshot = SharedModels.all.single { it.name == name }
        assertEquals(2, snapshot.holders)
        assertEquals(listOf("high", "low"), a.labels.sorted())
        assertEquals("low", a.predict("one"))
        assertEquals(1, snapshot.runs)
        assertNotNull(snapshot.lastRunAt)
        assertTrue(a.toString().startsWith("sessionMod $name v1") && (a.getStatus() as ModuleManifest).name == name)
        a.close()
        a.close()
        assertEquals(1, snapshot.holders)
        assertTrue("was closed" in assertFailsWith<IllegalStateException> { a.predict("one") }.message!!)
        // Trained again: who holds the one before keeps it
        build()
        val c = SharedModels.take(name)
        assertEquals(2, SharedModels.all.count { it.name == name })
        assertTrue(SharedModels.close(snapshot.id))
        assertFalse(SharedModels.close(snapshot.id))
        assertTrue("was terminated" in assertFailsWith<IllegalStateException> { b.predict("one") }.message!!)
        b.close()
        assertEquals("high", c.predict("four"))
        c.close()
        assertTrue(SharedModels.all.none { it.name == name })
        assertTrue("not a package" in assertFailsWith<IllegalArgumentException> { SharedModels.take("x.jar") }.message!!)
        assertTrue("not found" in assertFailsWith<IllegalArgumentException> { SharedModels.take("no-such") }.message!!)
    }
}
