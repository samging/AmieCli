package org.amie.cli

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.runtime.ModelServer
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import org.example.project.components.terminal.window.controller.modules.*
import java.io.File
import java.net.URI
import java.net.http.*
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.*

/** Projects, imported and text models, serving, the book and the sessions of another process, through their commands */
class ManyCommandsTest {
    private val stamp = System.nanoTime()
    private val name = "many-$stamp"

    @BeforeTest fun start() = testAmp()
    @AfterTest fun stop() {
        ScriptTemplates.list().filter { "$stamp" in it.name }.forEach { ScriptTemplates.delete(it.id) }
        Projects.dir(name).deleteRecursively()
        File(AmpFolder.dir, "env/$name").deleteRecursively()
        if (moduleExists(name)) deleteModule(name)
        ModelFolders.amp.typesOf(name).forEach { it.second.deleteRecursively() }
        TextModels.folder(name).deleteRecursively()
    }

    private fun Printed.ok(vararg parts: String) = also { assertEquals(Amie.EXIT_OK, code, out + err); parts.forEach { p -> assertTrue(p in out, "$p in\n$out") } }
    private fun Printed.fails(part: String) = also { assertNotEquals(Amie.EXIT_OK, code, out); assertTrue(part in err, "$part in\n$err") }

    @Test
    fun `the templates of a project are put in order, moved, taken out and run`() {
        listOf("one", "two", "three").forEach { ScriptTemplates.save("$it $stamp", "log(\"ran $it\")") }
        vektor("new $name").ok()
        vektor("project run $name").fails("has no templates yet")
        vektor("project add $name \"one $stamp\" \"two $stamp\"").ok("runs 2 templates: one $stamp, two $stamp")
        vektor("project add $name \"three $stamp\" --at 1").ok("three $stamp, one $stamp, two $stamp")
        vektor("project add $name \"two $stamp\" --at 2").ok("three $stamp, two $stamp, one $stamp")
        vektor("project add $name \"two $stamp\"").ok("runs 3 templates")
        vektor("project show $name").ok("1. three $stamp", "3. one $stamp", "env: $name")
        vektor("project remove $name \"THREE $stamp\"").ok("taken out of '$name'")
        vektor("project remove $name nothing").fails("has no template 'nothing'")
        val ran = vektor("project run $name").ok("1/2 two $stamp", "2/2 one $stamp", "ran two", "ran one")
        assertTrue(ran.out.indexOf("ran two") < ran.out.indexOf("ran one"))
        // One that fails stops the ones after it
        ScriptTemplates.save("two $stamp", "error(\"it broke\"); throw IllegalStateException(\"it broke\")")
        assertFalse("ran one" in vektor("project run $name").fails("stopped: two $stamp failed").out)
        ScriptTemplates.delete(ScriptTemplates.list().single { it.name == "two $stamp" }.id)
        vektor("project show $name").ok("gone from AMP/templates")
        vektor("project list").ok("(gone)", name)
        vektor("project run $name").fails("it is gone from AMP/templates")
        vektor("project edit $name").ok("templates.txt")
        vektor("project add $name").fails("the template to add")
        vektor("project add $name \"one $stamp\" --at 0").fails("--at needs a place")
        vektor("project add $name none-$stamp").fails("No template")
        for (bad in listOf("nobody-$stamp", "..", ".", "a/b")) vektor("project show $bad").fails("No project")
    }

    @Test
    fun `an imported model is described by its files, whatever they are`() {
        val dir = File(ModelFolders.amp.typeDir(ModelFolders.ModelType.ofWord("onnx")!!), name).apply { mkdirs() }
        fun put(n: String, t: String) = File(dir, n).writeText(t)
        put("source.json", """{"repo":"some/speech","revision":"0123456789abcdef","format":"onnx","files":[],"downloadedAt":"2026-01-02T03:04:05Z","task":"automatic-speech-recognition","labels":["yes","no"]}""")
        listOf("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx").forEach { put(it, "graph") }
        put("config.json", """{"decoder_start_token_id": 3, "eos_token_id": [5, 6]}""")
        put("tokenizer.json", "{}")
        vektor("model info $name").ok("from some/speech (01234567), 2026-01-02", "task: Speech recognition", "encoder: encoder_model.onnx", "decoder with past:", "start 3 (decoder_start_token_id), end 5", "labels: yes, no", "an encoder and decoder pair")
        listOf("encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx").forEach { File(dir, it).delete() }
        put("model.onnx", "graph")
        vektor("model info $name").ok("model: model.onnx", ".predict(text) the label")
        vektor("model list").ok("some/speech")
        vektor("model check $name").fails("did not open")
        vektor("model remove $name").ok("removed, with what was converted from it")
        assertFalse(dir.exists())
    }

    /** What a link in a model's folder points to is somebody else's: only the link goes */
    @Test
    fun `removing a text model leaves what its links point to`() {
        val dir = TextModels.folder(name).apply { mkdirs() }
        File(dir, "genai_config.json").writeText("{}")
        val shared = File(AmpFolder.dir, "shared-$stamp").apply { mkdirs() }
        File(shared, "weights.bin").writeText("mine")
        java.nio.file.Files.createSymbolicLink(File(dir, "weights").toPath(), shared.toPath())
        vektor("model info $name").ok("a text model")
        vektor("model remove $name").ok("text model '$name' removed")
        assertFalse(dir.exists())
        assertEquals("mine", File(shared, "weights.bin").readText())
        shared.deleteRecursively()
    }

    @Test
    fun `a model is served until it is stopped`() {
        buildSwitch(name)
        vektor("model serve $name --port x").fails("--port needs a number")
        vektor("model serve nobody-$stamp").fails("No built model")
        lateinit var printed: Printed
        val port = java.net.ServerSocket(0).use { it.localPort }
        val serving = thread { printed = vektor("model serve $name --port $port") }
        val until = System.nanoTime() + TimeUnit.SECONDS.toNanos(30)
        while (!ModelServer.isListening(name) && serving.isAlive && System.nanoTime() < until) Thread.sleep(20)
        if (serving.isAlive) {
            HttpClient.newHttpClient().use { it.send(HttpRequest.newBuilder(URI("http://127.0.0.1:$port/no/such/path")).build(), HttpResponse.BodyHandlers.ofString()) }.let { assertEquals(404, it.statusCode()) }
            ModelServer.stop(name)
        }
        serving.join(30_000)
        assertFalse(serving.isAlive, "it ends once nothing listens")
        // Its encoder isn't a real one, so it may refuse to start; either way it says so and leaves
        assertTrue("answers POST/GET at http://127.0.0.1:$port" in printed.out || "could not start serving" in printed.err, printed.out + printed.err)
        assertFalse(ModelServer.isListening(name))
    }

    @Test
    fun `the book is written once and its place is printed`() {
        val book = File(vektor("docs path").ok().out.trim())
        val at = book.lastModified()
        assertTrue("<html" in book.readText().lowercase())
        assertEquals(book, LearnBook.writeToAmp())
        assertEquals(at, book.lastModified())
        val os = System.getProperty("os.name")
        try {
            // No such opener on this system, or none that opens this: it says where the page is
            System.setProperty("os.name", if (os.startsWith("Windows")) "Linux" else "Windows")
            assertEquals(Amie.EXIT_ERROR, printed { LearnBook.openInBrowser("nowhere:$stamp") }.also { assertTrue("it is at nowhere:$stamp" in it.err) }.code)
        } finally { System.setProperty("os.name", os) }
    }

    @Test
    fun `scripts run at the same time each run their own`() {
        val agent = java.lang.management.ManagementFactory.getRuntimeMXBean().inputArguments.filter { it.startsWith("-javaagent:") && "jacoco" in it }
        val java = listOf(File(System.getProperty("java.home"), "bin/java").path, "-Xmx512m") + agent + listOf("-cp", System.getProperty("java.class.path"), "org.amie.cli.MainKt")
        val runs = (1..4).map { n ->
            val script = File(AmpFolder.dir, "side-$stamp-$n.kts").apply { writeText("log(\"script $n of $stamp\")\n") }
            val log = File(AmpFolder.dir, "side-$stamp-$n.log")
            val run = ProcessBuilder(java + script.path).redirectErrorStream(true).redirectOutput(log).apply { environment()["AMIE_AMP_DIR"] = AmpFolder.dir.toString() }.start()
            Triple(run, script, log)
        }
        try {
            runs.forEachIndexed { i, (run, _, log) ->
                assertTrue(run.waitFor(90, TimeUnit.SECONDS), log.readText())
                assertEquals(0, run.exitValue(), log.readText())
                assertEquals(listOf("script ${i + 1} of $stamp"), log.readLines().filter { "of $stamp" in it }, log.readText())
            }
        } finally {
            runs.forEach { (run, script, log) -> run.destroyForcibly(); script.delete(); log.delete() }
        }
    }

    @Test
    fun `the sessions of another process are listed and closed from here`() {
        assertTrue(LiveView.names("12#3") && LiveView.names("12:all") && !LiveView.names("lamp"))
        assertTrue("Not a session of another process" in LiveView.terminate("lamp"))
        assertTrue("No process 999999999 answers" in LiveView.terminate("999999999:all"))
        val script = File(AmpFolder.dir, "wait-$stamp.kts").apply { writeText("log(\"up\")\nval end = java.io.File(\"${AmpFolder.dir.invariantSeparatorsPath}/stop-$stamp\")\nwhile (!end.exists()) Thread.sleep(50)\nlog(\"down\")\n") }
        val log = File(AmpFolder.dir, "wait-$stamp.log")
        val agent = java.lang.management.ManagementFactory.getRuntimeMXBean().inputArguments.filter { it.startsWith("-javaagent:") && "jacoco" in it }
        val other = ProcessBuilder(listOf(File(System.getProperty("java.home"), "bin/java").path, "-Xmx512m") + agent + listOf("-cp", System.getProperty("java.class.path"), "org.amie.cli.MainKt", script.path))
            .redirectErrorStream(true).redirectOutput(log).apply { environment()["AMIE_AMP_DIR"] = AmpFolder.dir.toString() }.start()
        try {
            val until = System.nanoTime() + TimeUnit.SECONDS.toNanos(60)
            while ("up" !in log.readText() && other.isAlive && System.nanoTime() < until) Thread.sleep(50)
            assertTrue(other.isAlive, log.readText())
            assertTrue(LiveView.lines().any { "pid ${other.pid()}" in it }, LiveView.lines().toString())
            vektor("session list").ok("pid ${other.pid()}")
            assertTrue("Nothing named 'nobody' is open" in LiveView.terminate("${other.pid()}:nobody"))
            File(AmpFolder.dir, "stop-$stamp").writeText("")
            assertTrue(other.waitFor(60, TimeUnit.SECONDS))
            assertEquals(0, other.exitValue(), log.readText())
            assertTrue("down" in log.readText())
            assertTrue(LiveView.lines().none { "pid ${other.pid()}" in it })
        } finally {
            other.destroyForcibly()
            listOf(script, log, File(AmpFolder.dir, "stop-$stamp")).forEach { it.delete() }
        }
    }
}
