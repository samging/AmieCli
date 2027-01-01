package org.example.project.components.terminal.export

import org.example.project.components.terminal.window.controller.export.*
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import org.example.project.components.terminal.training.*
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.getDirectory
import java.io.File
import java.util.jar.JarFile
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** A script as a folder that runs on its own; the jars it carries are empty ones here */
class ScriptExportTest {
    private val dir = kotlin.io.path.createTempDirectory("export").toFile()
    private val amp = File(getDirectory().toString())
    private val name = "exp-${System.nanoTime()}"
    private val jars = listOf("kotlin-compiler-embeddable-2.3.21.jar", "kotlin-stdlib-2.3.21.jar", "kotlin-stdlib-2.0.0.jar", "gradle-api-8.jar")
        .map { jar(File(dir, "cp/$it"), "x.txt" to "x") }
    private val classes = File(dir, "classes/a").apply { mkdirs() }.also { File(it, "B.class").writeText("b") }.parentFile

    @AfterTest fun stop() { dir.deleteRecursively(); if (moduleExists(name)) deleteModule(name); ScriptTemplates.list().filter { it.name.startsWith(name) }.forEach { ScriptTemplates.delete(it.id) } }

    private fun jar(file: File, vararg entries: Pair<String, String>): File = file.apply {
        parentFile.mkdirs()
        JarOutputStream(outputStream()).use { out -> entries.forEach { (n, t) -> out.putNextEntry(ZipEntry(n)); out.write(t.toByteArray()); out.closeEntry() } }
    }

    private fun plan(code: String, options: ExportOptions = ExportOptions()) =
        ScriptExporter.plan(code, "My script", "main.kts", options.copy(classPath = jars + classes, mode = ExportMode.SCRIPT, modelsRoot = File(dir, "models"), fetchJars = false))

    @Test
    fun aBundleHoldsTheScriptItsDataAndHowToRunIt() {
        val data = File(amp, "$name.csv").apply { writeText("text,label\na,b\n") }
        try {
            val plan = plan("val d = readFile(File(\"${data.name}\"))\nval k = System.getenv(\"MY_API_KEY\")\nSystem.getenv(\"LANG\")\nshell(\"ls\")")
            assertEquals(emptyList(), plan.problems)
            assertTrue(plan.bytes > 0)
            val steps = ArrayList<String>()
            val out = ScriptExporter.write(plan, File(dir, "bundle")) { step, _ -> steps += step }
            for (file in listOf("run.sh", "run.bat", "run.jar", "README.md", "secrets.env", ".gitignore", "bundle.json", "AMP/pluginDir/main.kts", "AMP/${data.name}", "lib/app-classes.jar"))
                assertTrue(File(out, file).isFile, file)
            assertTrue(File(out, "run.sh").canExecute() && "run.jar" in steps)
            val manifest = BundleManifest.read(File(out, "bundle.json"))
            assertEquals("21 to 24", manifest.javaRange)
            assertEquals(listOf("MY_API_KEY"), manifest.secrets.map { it.name })
            assertEquals(listOf(data.name), manifest.data)
            assertTrue(manifest.notes.any { "shell commands" in it })
            // Every file as it is listed, the one to fill in and the list itself left out
            manifest.files.forEach { assertEquals(it.sha256, ScriptExporter.sha256(File(out, it.path)), it.path) }
            assertTrue(manifest.files.none { it.path == "secrets.env" })
            assertTrue("MY_API_KEY=" in File(out, "secrets.env").readText())
            val readme = File(out, "README.md").readText()
            assertTrue("`MY_API_KEY`" in readme && "The script also reads: `LANG`" in readme && data.name in readme)
            // One version of each jar, none of the build's, in the class path's order
            val lib = JarFile(File(out, "run.jar")).use { it.manifest.mainAttributes.getValue("Class-Path") }
            assertEquals("lib/kotlin-compiler-embeddable-2.3.21.jar lib/kotlin-stdlib-2.3.21.jar lib/app-classes.jar", lib)
            assertFailsWith<IllegalArgumentException> { ScriptExporter.write(plan, out) }
        } finally { data.delete() }
    }

    @Test
    fun whatCantGoIsAProblemUnlessItIsAllowed() {
        val code = "initModel(\"no-such-model\")\ninitModel(pick())\nval password = \"hunter2\"\ngroup(\"nobody\")\ntemplate(\"gone\")"
        val problems = plan(code).problems.joinToString("\n")
        for (part in listOf("no-such-model", "line 2: initModel(…) names a model only when it runs", "line 3 of the script holds", "group 'nobody' isn't in env", "template 'gone' isn't saved here")) assertTrue(part in problems, "$part in\n$problems")
        assertEquals(plan(code).problems, plan(code, ExportOptions(allowMissing = true)).manifest.missing)
    }

    @Test
    fun aModelGoesWithoutWhatItWasAsked() {
        buildTopics(name)
        File(moduleDir(name), "incoming.jsonl").writeText("{\"text\": \"private\"}\n")
        val plan = plan("initModel(\"$name\")", ExportOptions(allowMissing = true))
        val models = plan.copies.map { it.to } + plan.generated.keys
        assertTrue(models.any { it.endsWith("$name/model.onnx") } && models.any { it.endsWith("$name/module.json") }, models.toString())
        assertTrue(models.none { "incoming" in it })
        assertEquals(listOf(name), plan.manifest.models.map { it.name })
    }

    @Test
    fun aTemplateItStartsGoesAlongWithWhatThatReaches() {
        val second = ScriptTemplates.save("$name two", "log(\"two\"); System.getenv(\"SECOND_SECRET\")")
        val first = ScriptTemplates.save("$name one", "template(\"$name two\")", "the first", listOf("Night", "night"))
        assertEquals(listOf("night"), first.tags)
        val plan = plan("coroutineTemplate(\"$name one\")")
        assertEquals(listOf(first.id, second.id), plan.manifest.templates)
        assertEquals(listOf("SECOND_SECRET"), plan.manifest.secrets.map { it.name })
        assertTrue("AMP/templates/${second.id}.kts" in plan.copies.map { it.to })
        assertTrue(plan("log(1)", ExportOptions(templates = setOf(second.name))).manifest.templates == listOf(second.id))
    }

    @Test
    fun theSmallThingsOfABundle() {
        assertEquals("My-script-bundle", ScriptExporter.folderName(" My script! "))
        assertEquals("script-bundle", ScriptExporter.folderName("??"))
        assertEquals("java -jar \"${File("/a b", "run.jar")}\" --template \"x\"", ScriptExporter.javaLine(File("/a b"), "x"))
        for (name in listOf(".env", "id_rsa", "client_secret_1.json", "key.pem", "github.json")) assertTrue(ScriptExporter.sensitive(File(name)), name)
        assertFalse(ScriptExporter.sensitive(File("data.csv")))
        val config = File(dir, "c.properties").apply { writeText("password = abcd1234") }
        assertTrue(ScriptExporter.holdsSecret(config)); config.writeText("password =\n"); assertFalse(ScriptExporter.holdsSecret(config))
        val manifest = BundleManifest(name = "n", source = "s", scriptSha256 = "", exportedAt = "", env = BundleEnv("e", "p"), paths = mapOf("/home/me/a \"b\".csv" to "a.csv"))
        assertEquals("readFile(File(\"a.csv\"))", ScriptExporter.pointInsideAmp("readFile(File(\"/home/me/a \\\"b\\\".csv\"))", manifest))
        assertEquals("readFile(File(\"${File("/x/a.csv").path.replace("\\", "\\\\")}\"))", BundleRunner.pointAtBundle("readFile(File(\"/home/me/a \\\"b\\\".csv\"))", manifest, File("/x")))
        assertEquals(BundleManifest.PLATFORMS, ExportCommand.platforms(listOf("--platform", "all")))
        assertEquals(listOf("linux-x64", "macos-arm64"), ExportCommand.platforms(listOf("a", "--platform", "linux-x64, macos-arm64,linux-x64")))
        assertEquals(emptyList(), ExportCommand.platforms(listOf("a")))
        assertTrue("lib/a.jar  g:a:1" in ScriptExporter.requireText(listOf(BundleRequirement("lib/a.jar", "g:a:1"))))
    }

    @Test
    fun aTemplateIsFoundByItsIdAndKeepsItWhenSavedAgain() {
        val made = ScriptTemplates.save("$name t", "initModel(\"m\"); group(\"g\") // initModel(\"no\")\n")
        assertEquals(listOf("model m", "group g"), made.uses)
        val again = ScriptTemplates.save("${name.uppercase()} T", "log(1)\nlog(2)\n")
        assertEquals(made.id to 2, again.id to again.lines)
        assertEquals("log(1)\nlog(2)\n", ScriptTemplates.load(made.id))
        assertEquals(1, ScriptTemplates.find(made.id)!!.loads)
        assertEquals("said", ScriptTemplates.describe(made.id, " said ", emptyList())!!.description)
        assertEquals("template ${made.id}", ExportCommand.find(made.id)!!.source)
        assertNull(ExportCommand.find("no such script"))
        assertTrue(ScriptTemplates.delete(made.id)); assertFalse(ScriptTemplates.delete(made.id))
        assertNull(ScriptTemplates.load(made.id)); assertNull(ScriptTemplates.describe(made.id, "", emptyList()))
        assertFailsWith<IllegalArgumentException> { ScriptTemplates.save(" ", "x") }
        assertFailsWith<IllegalArgumentException> { ScriptTemplates.save("x", " ") }
    }
}
