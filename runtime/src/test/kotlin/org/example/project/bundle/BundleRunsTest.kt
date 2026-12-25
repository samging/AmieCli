package org.example.project.bundle

import org.example.project.components.terminal.initMod.ModelFixtures
import org.example.project.components.terminal.window.controller.console.*
import org.example.project.components.terminal.window.controller.export.*
import org.example.project.components.terminal.window.controller.script.ScriptEngineCache
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import org.example.project.getDirectory
import java.io.File
import java.lang.management.ManagementFactory
import java.nio.file.Files
import java.util.Collections
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit
import java.util.jar.JarFile
import kotlin.test.*

/** A script exported as a bundle and then run as its reader runs it: java -jar run.jar, in a process of its own */
class BundleRunsTest {
    private class Ran(val code: Int, val out: String, val err: String) {
        fun shows(vararg parts: String) = also { parts.forEach { p -> assertTrue(p in out + err, "'$p' in\n$out\n--- errors\n$err") } }
        fun exits(expected: Int) = also { assertEquals(expected, code, "$out\n--- errors\n$err") }
    }

    private val dir = Files.createTempDirectory("bundle").toFile().canonicalFile
    private val stem = "bundled-${System.nanoTime()}"
    private val said = Collections.synchronizedList(ArrayList<String>())
    private val before = headlessConsole

    @BeforeTest fun start() { headlessConsole = { said += it.message.orEmpty() } }
    @AfterTest fun stop() {
        headlessConsole = before
        ScriptTemplates.list().filter { it.name.startsWith(stem) }.forEach { ScriptTemplates.delete(it.id) }
        dir.deleteRecursively()
    }

    /** Beside this one, so several run at once; the coverage agent goes along when there is one */
    private fun java(args: List<String>, env: Map<String, String?> = emptyMap(), input: String = ""): CompletableFuture<Ran> = CompletableFuture.supplyAsync {
        val agent = ManagementFactory.getRuntimeMXBean().inputArguments.filter { it.startsWith("-javaagent:") && "jacoco" in it }
        val files = List(2) { Files.createTempFile(dir.toPath(), "out", ".txt").toFile() }
        val process = ProcessBuilder(listOf(File(System.getProperty("java.home"), "bin/java").path, "-Xmx512m") + agent + args)
            .redirectOutput(files[0]).redirectError(files[1])
            .apply { environment().remove("AMIE_AMP_DIR"); env.forEach { (k, v) -> if (v == null) environment().remove(k) else environment()[k] = v } }.start()
        process.outputStream.use { it.write(input.toByteArray()) }
        if (!process.waitFor(120, TimeUnit.SECONDS)) { process.destroyForcibly(); fail("it didn't end: $args\n${files.joinToString("\n") { it.readText() }}") }
        Ran(process.exitValue(), files[0].readText(), files[1].readText())
    }

    private fun script(text: String) = File(dir, "$stem.kts").apply { writeText(text) }

    @Test
    fun `a compiled bundle checks itself, lists what it holds and runs it without the app`() {
        ScriptTemplates.save("$stem Second", "log(\"the second ran\")")
        File(getDirectory().toString(), "$stem.csv").writeText("text,label\na,b\nc,d\n")
        val out = File(dir, "out")
        val file = script("""
            val rows = source("$stem.csv")
            log("read ${'$'}{rows!!.samples().size} rows and '${'$'}{input()}', then ${'$'}{input()}")
            if (System.getenv("BUNDLE_API_KEY") == "fail") error("told to fail").also { throw IllegalStateException("told to fail") }
            fun later() = template("$stem Second")
        """.trimIndent())
        assertEquals(out.path, assertNotNull(ModelFixtures.script().exportJvm(file.path, out.path), said.joinToString("\n")))
        assertNull(ModelFixtures.script().exportJvm(file.path, out.path), "a folder that isn't empty is left alone")
        // What it carries is cut down to what the script reaches: no compiler
        assertTrue(File(out, "lib").list()!!.none { "compiler" in it }, File(out, "lib").list()!!.toList().toString())
        assertNotNull(JarFile(File(out, "lib/${ScriptExporter.SCRIPTS_JAR}")).use { j -> j.entries().toList().firstOrNull { it.name.endsWith(".class") } })

        val jar = listOf("-jar", File(out, "run.jar").path)
        val own = File(dir, "amp")
        val runs = mapOf(
            "run" to java(jar, input = "typed\n", env = mapOf("BUNDLE_API_KEY" to "x")),
            "list" to java(jar + "--list"), "check" to java(jar + "--check", mapOf("BUNDLE_API_KEY" to "x")),
            "unset" to java(jar + "--check", mapOf("BUNDLE_API_KEY" to null)),
            "template" to java(jar + listOf("--template", "$stem second", "--levels", "info,internal")),
            "none" to java(jar + listOf("--template", "nothing")), "usage" to java(jar + "--nonsense"), "help" to java(jar + "--help"),
        ).mapValues { it.value.get() }
        runs.getValue("run").exits(0).shows("read 2 rows and 'typed', then null")
        runs.getValue("list").exits(0).shows("main      $stem.kts", "$stem Second")
        runs.getValue("check").exits(0).shows("ok  java", "ok  files", "ok  classes")
        runs.getValue("unset").exits(1).shows("NO  secret", "BUNDLE_API_KEY is not set")
        runs.getValue("template").exits(0).shows("the second ran")
        runs.getValue("none").exits(2).shows("No template 'nothing' in this bundle; it has: $stem Second")
        runs.getValue("usage").exits(2).shows("Runs this bundle's script.")
        runs.getValue("help").exits(0)
        java(jar, mapOf("AMIE_AMP_DIR" to own.path, "BUNDLE_API_KEY" to "fail"), "a\nb\n").get().exits(1).shows("told to fail", "then b")
        assertTrue(File(own, "$stem.csv").isFile && File(own, "logs.txt").readText().contains("told to fail"), "it worked in the folder it was given")
        // A file cut short is found before it is run
        val lib = File(out, "lib/${ScriptExporter.SCRIPTS_JAR}")
        lib.writeBytes(lib.readBytes().copyOf(100))
        java(jar + "--check", mapOf("BUNDLE_API_KEY" to "x")).get().exits(1).shows("NO  files", "wrong size or missing", ScriptExporter.SCRIPTS_JAR)
        File(getDirectory().toString(), "$stem.csv").delete()
    }

    @Test
    fun `the export's command plans, writes and refuses`() {
        val amp = mapOf("AMIE_AMP_DIR" to getDirectory().toString())
        val command = listOf("-cp", System.getProperty("java.class.path"), ExportCommand::class.java.name, ExportCommand.FLAG)
        val good = script("log(\"text \" + 1)").path
        val bad = File(dir, "bad.kts").apply { writeText("val a: Int = \"x\"\n") }.path
        val out = File(dir, "text")
        val runs = listOf(
            java(command + listOf(good, "--plan", "--platform", "all"), amp), java(command + listOf(bad, "--out", File(dir, "b").path), amp),
            java(command + listOf(good), amp), java(command + listOf("no-such-script", "--plan"), amp),
            java(command + listOf(good, "--plan", "--platform", "amiga"), amp), java(command + listOf(good, "--out", out.path, "--script"), amp),
        ).map { it.get() }
        runs[0].exits(0).shows("$stem ($stem.kts)", "platforms: ", "linux-arm64")
        runs[1].exits(1).shows("the script doesn't compile", "main.kts:1:12: Initializer type mismatch")
        assertFalse(File(dir, "b/run.jar").exists())
        runs[2].exits(2).shows("Exports a script of amie pilot")
        runs[3].exits(1).shows("No script 'no-such-script'")
        runs[4].exits(1).shows("No platform amiga")
        runs[5].exits(0).shows("Bundle written to ${out.path}")
        val jar = listOf("-jar", File(out, "run.jar").path)
        val text = listOf(java(jar), java(jar + listOf("--template", "x")), java(jar + "--list")).map { it.get() }
        // The script compiler stops on Java 25, and the bundle says which it takes
        if (Runtime.version().feature() > 24) text[0].exits(2).shows("This bundle needs Java 21 to 24") else text[0].exits(0).shows("text 1")
        assertEquals(2, text[1].code)
        text[2].exits(0).shows("main")
    }

    @Test
    fun `a script is compiled with its errors at their own lines`() {
        val classPath = System.getProperty("java.class.path").split(File.pathSeparator).map(::File)
        val compiled = CompiledScripts.compile("import java.io.File\nlog(File(\"a\").name)", "main.kts", classPath)
        assertTrue(compiled.classes.keys.any { it.endsWith(".class") })
        val problems = assertFailsWith<ExportFailed> { CompiledScripts.compile("log(1)\n\nval n = nothing\n", "main.kts", classPath) }.problems
        assertTrue(problems.any { it.startsWith("main.kts:3") && "nothing" in it }, problems.toString())
        val jar = File(dir, "a/scripts.jar")
        CompiledScripts.writeJar(listOf(compiled, compiled), jar)
        assertEquals(compiled.classes.size + 1, JarFile(jar).use { it.entries().toList().size }, "each class once")
        assertTrue(compiled.classes.filterKeys { it.endsWith(".class") }.values.any { "java/io/File" in CompiledRuntime.referenced(it) })
        assertNotNull(ScriptEngineCache.classLoader)
        assertEquals(ExportMode.SCRIPT to ExportMode.COMPILED, ExportMode.of("script") to ExportMode.of("?"))
    }

    @Test
    fun `the jars with natives keep those of the platforms asked for`() {
        assertEquals(listOf("macos-arm64", "windows-x64", "linux-x64"), listOf("Mac OS X" to "aarch64", "Windows 11" to "amd64", "Linux" to "x86_64").map { CompiledRuntime.platform(it.first, it.second) })
        val ort = CompiledRuntime.keeps(File("onnxruntime-1.31.1.jar"), listOf("linux-x64"))!!
        assertTrue(ort("ai/onnxruntime/native/linux-x64/a.so") && ort("ai/onnxruntime/OrtSession.class"))
        assertFalse(ort("ai/onnxruntime/native/osx-aarch64/a.dylib") || ort("ai/onnxruntime/native/linux-x64/a.dSYM/x"))
        val tokenizers = CompiledRuntime.keeps(File("tokenizers-0.31.0.jar"), BundleManifest.PLATFORMS)!!
        assertTrue(tokenizers("native/lib/tokenizers.properties") && tokenizers("native/lib/win-x86_64/cpu/a.dll"))
        assertNull(CompiledRuntime.keeps(File("gson-2.jar")))
        assertFailsWith<IllegalArgumentException> { CompiledRuntime.natives("amiga") }
    }
}
