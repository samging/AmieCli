package org.example.project.sandbox

import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.window.controller.console.*
import org.example.project.components.terminal.window.controller.envBuilder.*
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.pluginEngine.JarInterpreter
import org.example.project.components.terminal.window.controller.sandbox.*
import org.example.project.components.terminal.window.controller.script.*
import org.example.project.components.terminal.window.controller.*
import org.example.project.components.terminal.window.controller.models.*
import org.example.project.getDirectory
import org.example.project.text.TinyOnnx.Companion.put
import java.io.File
import java.util.Collections
import java.util.jar.*
import java.util.zip.ZipEntry
import kotlin.test.*

/** What a plugin jar's static methods do for importPlugin */
object PluginMain {
    var mains = 0
    @JvmStatic fun run(): String = "ran in " + Thread.currentThread().contextClassLoader.name
    @JvmStatic fun fails(): String = throw IllegalStateException("plugin broke")
    @JvmStatic fun main(args: Array<String>) { mains++ }
}

/** The script API's own calls, headless: what each says on the console when it works and when it can't */
class SandboxApiRunTest {
    private val said = Collections.synchronizedList(ArrayList<ResponseDto>())
    private val stem = "sandbox-${System.nanoTime()}"
    private val amp = File(getDirectory().toString())
    private val before = headlessConsole
    private val vektor = ModelFixtures.script()

    @BeforeTest fun start() { headlessConsole = { said += it } }
    @AfterTest fun stop() {
        headlessConsole = before
        ErrorHelp.answerer = LocalTextModel
        JarInterpreter.shared.quitAll()
        File(amp, "pluginDir").listFiles { f -> f.name.startsWith(stem) }?.forEach { it.delete() }
        File(amp, "pluginDir/corePlugins.json").delete()
        ModelFixtures.forget(stem)
    }

    private fun says(part: String) = assertTrue(said.any { part in it.message.orEmpty() }, "$part in\n${said.joinToString("\n") { it.message.orEmpty() }}")
    private fun jar(name: String, main: String?): File = File(amp, "pluginDir/$stem-$name.jar").apply {
        parentFile.mkdirs()
        val manifest = Manifest().apply { mainAttributes[Attributes.Name.MANIFEST_VERSION] = "1.0"; main?.let { mainAttributes[Attributes.Name.MAIN_CLASS] = it } }
        JarOutputStream(outputStream(), manifest).use { it.putNextEntry(ZipEntry("x.txt")); it.closeEntry() }
    }

    @Test
    fun `a plugin jar is run by its main class, and says why it could not be`() {
        val good = jar("good", PluginMain::class.java.name)
        vektor.importPlugin(good.name)
        says("-> ran in vektor-jar-${good.name}")
        says("importPlugin: no ")
        File(amp, "pluginDir").put("corePlugins.json", "{")
        vektor.importPlugin("$stem-none.jar")
        says("core plugins not read"); says("$stem-none.jar not found")
        File(amp, "pluginDir").put("corePlugins.json", """{"name":"core set","path":"p","metadata":{"file_size_bytes":1,"encoding":"u","created_at":"c","last_modified_by":"l","tags":[],"checksum":"s"}}""")
        vektor.importPlugin(jar("bare", null).name)
        says("core set"); says("returned nothing"); says("no Main-Class in its manifest")
        val runner = JarInterpreter()
        assertNull(runner.run(good.path, methodName = "fails"))
        says("plugin broke")
        assertNull(runner.run(good.path, "no.such.Type"))
        PluginMain.mains = 0
        assertNull(runner.run(good.path, methodName = "none"))
        assertEquals(1, PluginMain.mains)
        assertEquals(listOf(good.name), runner.running)
        assertTrue(runner.quit(good.name))
        assertFalse(runner.quit(good.name))
        assertNull(runner.run("/no/such.jar"))
    }

    @Test
    fun `the build settings, the env and the inputs of a script`() {
        vektor.implementation(BuildSettings(mapOf("a" to "b")))
        says("a compiled bundle takes no build settings")
        vektor.import(SettingsEnv("other-env", "local"))
        says("must be selected with a literal environment")
        vektor.validateMetrics(kotlin.io.path.Path("m"), kotlin.io.path.Path("a"), kotlin.io.path.Path("b"))
        says("validateMetrics")
        assertEquals(ScriptEnvironments.open(DEFAULT_ENV).print(), vektor.internalEnv())
        vektor.saveState("$stem", "{\"a\":1}")
        assertEquals("{\"a\":1}", vektor.loadState(stem))
        assertTrue(stem in vektor.listStates())
        assertNull(vektor.loadState("$stem-none"))
        says("no state '$stem-none'")
        vektor.saveState("../../$stem", "x")
        assertFalse(File(amp.parentFile.parentFile, "$stem.json").exists())
    }

    @Test
    fun `a model file is opened by its path, and one that isn't one says why`() {
        val file = ModelFixtures.onnxFile("$stem.onnx")
        val sessions = OrtSessions.all.size
        try {
            assertNotNull(vektor.importModelOnnx(file)).use { assertEquals(3, it.inference(ModelFixtures.TEXT).size) }
            assertNotNull(vektor.importModel(file)).use { assertEquals(3, it.inference(ModelFixtures.TEXT).size) }
            assertNull(vektor.importModelOnnx(File("/no/such.onnx")))
            assertNull(vektor.importModel(File("/no/such.onnx")))
            says("importModel: ")
            val bad = File(file.parentFile, "$stem-bad.onnx").apply { writeText("not a graph") }
            assertNull(vektor.importModelOnnx(bad))
            bad.delete()
        } finally { file.delete() }
        assertEquals(sessions, OrtSessions.all.size)
    }

    @Test
    fun `handleBy asks the model there is about the errors`() {
        assertEquals("", vektor.handleBy(emptyList<String>()))
        says("the error terminal is empty")
        val answers = object : ScriptAnswerer {
            var names = emptyList<String>()
            override fun models() = names
            override fun isOpen(model: String) = true
            override fun open(model: String) {}
            override fun answer(model: String, system: String, question: Question) = if (model == "small") throw NotOpened("no room") else "use val"
            override fun close() {}
        }
        ErrorHelp.answerer = answers
        assertEquals("", vektor.handleBy("boom"))
        says("no text model in AMP/models/text")
        answers.names = listOf("small")
        assertEquals("", vektor.handleBy(IllegalStateException("boom")))
        says("handleBy: no room")
        answers.names = listOf("big")
        assertEquals("use val", vektor.handleBy("boom"))
        assertEquals("kept", vektor.handleBy({ "kept" }) { throw IllegalStateException() })
    }

    @Test
    @Suppress("DEPRECATION")
    fun `the names before still work and say their new ones`() {
        assertEquals(3, vektor.ortForever("s-$stem") { 3 })
        says("ortForever is called ortStatic now")
        assertFails { vektor.sharedModel("no-such") }
        says("sharedModel is called sessionMod now")
        assertNull(vektor.importModelTensorflow(kotlin.io.path.Path("/no/such")))
        says("importModelTensorflow is importModel now")
        assertEquals(5, vektor.ortClosable { vektor.ortLimited("l-$stem", 1) { vektor.ortRequired("r-$stem") { vektor.quietly { 5 } } } })
        assertNotNull(vektor.ortScopes.print())
        assertEquals(emptyList(), vektor.queue("no-such"))
        assertFalse(vektor.rollback("no-such", 1))
        assertEquals(emptyList(), vektor.versions("no-such"))
        assertNull(vektor.textsToLabel("no-such", File("/no.csv")))
        assertFalse(vektor.checkData(emptyList<String>()))
        assertNull(vektor.relate(null, File("x")))
        assertNull(vektor.exportJvm("no such script"))
        says("exportJvm: no script")
    }

    @Test
    fun `every session open is listed with a way to end it`() {
        ModelFixtures.importedFolder(stem, mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        val open = vektor.initModel(stem)
        assertTrue(openSessions().any { it.kind == KIND_ONNX || it.kind == KIND_MODEL || it.kind == KIND_IMPORTED })
        terminateAllSessions()
        assertFails { open.inference(ModelFixtures.TEXT) }
        assertTrue(openSessions().none { stem in it.toString() })
    }

    @Test
    fun `a line of the prompt is complete, or waits for more`() {
        val whole = listOf("val a = 1", "log(\"a(\")", "listOf(1,\n2)", "'('", "a++", "if (a) b", "} while (x)", "fun f() = 3", "\"open", "// (", "/* ( */ 1", "\"\"\"a \"(\" \"\"\"", "\"${'$'}{f(\"x\")}\"", "")
        val open = listOf("log(", "val a =", "a &&", "if (a)", "else", "fun f(a: Int): Int", "/* a /* b */", "\"\"\"a", "listOf(1,", "when (x) {", "for (i in 1..3)", "try", "\"${'$'}{f(")
        whole.forEach { assertTrue(ConsoleBlocks.complete(it), "complete: $it") }
        open.forEach { assertFalse(ConsoleBlocks.complete(it), "waits: $it") }
        assertTrue(ConsoleBlocks.bracketsClosed("if (a)") && !ConsoleBlocks.bracketsClosed("f("))
    }
}
