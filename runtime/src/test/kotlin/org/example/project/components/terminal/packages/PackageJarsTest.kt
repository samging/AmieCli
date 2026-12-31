package org.example.project.components.terminal.packages

import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.pluginEngine.*
import org.example.project.getDirectory
import java.io.File
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** A package as someone writes it: answers its text in capitals, "boom" throws, and it is given its config folder */
class UpperPackage {
    private var folder: File? = null
    fun configure(dir: File) { folder = dir }
    fun run(text: String): List<String> {
        if (text == "boom") throw IllegalStateException("it went boom")
        if (text == "config") return File(folder, "settings.properties").readLines()
        return listOf(text.uppercase())
    }
    fun close() { closed++ }
    companion object { var closed = 0 }
}

/** What a jar without a package class holds */
class NoPackage { fun other() = 1 }

/** Package jars: checked, opened, asked, tested, received, configured and collected */
class PackageJarsTest {
    private val pluginDir = File(getDirectory().toString(), "pluginDir").apply { mkdirs() }
    private val stem = "upper-${System.nanoTime()}"
    private val name = "$stem.jar"
    private val temp = kotlin.io.path.createTempDirectory("jars").toFile()
    private val said = java.util.Collections.synchronizedList(ArrayList<String>())

    @BeforeTest fun start() { headlessConsole = { said += it.message.orEmpty() } }

    @AfterTest fun stop() {
        headlessConsole = null
        JarPackages.closeAll()
        pluginDir.listFiles { f -> f.name.startsWith(stem) }?.forEach { it.delete() }
        File(pluginDir, "config").listFiles { f -> f.name.startsWith(stem) }?.forEach { it.deleteRecursively() }
        temp.deleteRecursively()
    }

    private fun jar(file: File, type: Class<*>, meta: String? = null): File {
        JarOutputStream(file.outputStream()).use { out ->
            fun entry(name: String, bytes: ByteArray) { out.putNextEntry(ZipEntry(name)); out.write(bytes); out.closeEntry() }
            val path = type.name.replace('.', '/') + ".class"
            entry(path, type.classLoader.getResourceAsStream(path)!!.readBytes())
            meta?.let { entry("META-INF/vektor/package.json", it.toByteArray()) }
        }
        return file
    }

    private val meta = """{"name": "Upper", "version": "1.2", "java": 21, "flags": [{"text": "stable"}],
        "config": [{"file": "settings.properties", "required": false, "template": "# what to add\nsuffix=\n# a secret one\napi_key=\n"}],
        "tests": [{"name": "capitals", "input": "a", "expect": "A"}, {"input": "b", "contains": "x"}, {"input": "c", "lines": 2}, {"input": "boom"}]}"""

    @Test
    fun aPackageIsOpenedAskedAndClosed() {
        jar(File(pluginDir, name), UpperPackage::class.java, meta)
        val session = JarPackages.open(name)
        assertEquals("pluginDir", session.source)
        assertEquals(UpperPackage::class.java.name, session.className)
        assertEquals(listOf("HI"), session.inference("hi"))
        assertTrue(session.inference("config").contains("suffix="), "it was given its config folder")
        assertEquals("it went boom", assertFailsWith<IllegalStateException> { session.inference("boom") }.message)
        assertEquals(3 to 0, session.runs to session.running)
        assertTrue("is a package, not a classifier" in assertFailsWith<IllegalStateException> { session.predict("x") }.message!!)
        assertTrue(session in JarPackages.open)
        val before = UpperPackage.closed
        assertTrue(JarPackages.close(session.id))
        session.close()
        assertEquals(before + 1, UpperPackage.closed)
        assertFailsWith<IllegalStateException> { session.inference("late") }
        assertFalse(JarPackages.close(session.id))
        val logged = JarPackages.sessionsLogFile(name).readText()
        assertTrue("(2 characters, not kept) -> (2 characters, not kept)" in logged, logged)
        assertFalse("HI" in logged || "\"hi\"" in logged || "it went boom" in logged, "what it was asked and said stays out of its log")
    }

    @Test
    fun itsTestsAreRunAndReported() {
        jar(File(pluginDir, name), UpperPackage::class.java, meta)
        val report = JarPackages.test(name)
        assertEquals(1 to 3, report.passed to report.failed)
        assertEquals("$name: 1 of 4 tests passed", report.summary())
        assertEquals(listOf(null, "no line contains \"x\" in \"B\"", "expected 2 lines, got 1", "threw IllegalStateException: it went boom"), report.results.map { it.reason })
        assertEquals(1, PackageMetadata.lastReport(name)!!.passed)
        val lines = PackageMetadata.requirements(File(pluginDir, name), null, PackageMetadata.read(File(pluginDir, name)), report.entryClass)
        assertTrue(lines.any { it.name == "Tests" && "1 passed, 3 failed" in it.detail && it.ok == false }, lines.toString())
        assertFalse(JarPackages.test("$stem-gone.txt").ok)
        // With none declared, a call with hello is the test
        jar(File(pluginDir, name), UpperPackage::class.java)
        assertTrue(JarPackages.test(name).let { it.smoke && it.ok && "answered 1 line(s)" in it.summary() })
    }

    @Test
    fun aJarIsCheckedBeforeItIsKept() {
        val good = JarPackages.check(jar(File(temp, name), UpperPackage::class.java, meta))
        assertTrue(good.ok, good.describe)
        assertTrue("no package class" in JarPackages.check(jar(File(temp, "no.jar"), NoPackage::class.java)).problem!!)
        assertTrue("not a readable jar" in JarPackages.check(File(temp, "text.jar").apply { writeText("text") }).problem!!)
        assertTrue("asks for Java 999" in JarPackages.check(jar(File(temp, "new.jar"), UpperPackage::class.java, """{"java": 999}""")).problem!!)
        assertTrue("names a.B as the package class" in JarPackages.check(jar(File(temp, "named.jar"), UpperPackage::class.java, """{"entry": "a.B"}""")).problem!!)

        val origin = JarOrigin(name, url = "https://example.com/$name", page = "https://example.com")
        assertTrue("did not answer with a jar" in assertFailsWith<IllegalArgumentException> { JarPackages.receive(name, "<html>".toByteArray(), origin) }.message!!)
        assertTrue("was not kept" in assertFailsWith<IllegalArgumentException> { JarPackages.receive(name, File(temp, "no.jar").readBytes(), origin) }.message!!)
        assertFalse(File(pluginDir, name).exists())
        assertTrue(JarPackages.receive(name, File(temp, name).readBytes(), origin).isFile)
        assertEquals(origin.url, JarPackages.origin(name)!!.url)
        assertNull(JarPackages.origin("$stem-gone.jar"))
    }

    @Test
    fun theKeysOfItsConfig() {
        jar(File(pluginDir, name), UpperPackage::class.java, meta)
        assertEquals(mapOf("settings.properties" to mapOf("suffix" to "", "api_key" to "")), JarPackages.config(name))
        val declared = PackageConfigFiles.declared(name, PackageMetadata.read(File(pluginDir, name))).single()
        assertTrue(declared.template && declared.empty == listOf("suffix", "api_key"))
        assertEquals(listOf("nokey"), JarPackages.setConfig(name, "suffix" to "a\\b = c", "nokey" to "1"))
        val file = declared.file
        assertEquals("a\\b = c", PackageConfigFiles.entries(file).first().value)
        assertEquals(listOf("what to add"), PackageConfigFiles.entries(file).first().hint)
        assertTrue("# a secret one" in file.readText() && !declared.template)
        assertEquals(emptyList(), PackageConfigFiles.set(file, mapOf("api_key" to "k", "more" to "1"), add = true))
        assertEquals("k" to "1", PackageConfigFiles.entries(file).let { e -> e.first { it.key == "api_key" }.value to e.first { it.key == "more" }.value })
        if ("posix" in file.toPath().fileSystem.supportedFileAttributeViews()) assertEquals("rw-------", java.nio.file.attribute.PosixFilePermissions.toString(java.nio.file.Files.getPosixFilePermissions(file.toPath())))
        assertFailsWith<IllegalArgumentException> { PackageConfigFiles.set(File(temp, "a.json"), mapOf("a" to "b")) }
        assertFailsWith<IllegalArgumentException> { PackageConfigFiles.copyIn(File(temp, "none"), file) }
        PackageConfigFiles.copyIn(File(temp, "in").apply { writeText("x=1\n") }, file)
        assertEquals(mapOf("x" to "1"), JarPackages.config(name)["settings.properties"])
        assertTrue(file in PackageConfigFiles.others("$stem-other.jar", "settings.properties"))
        assertTrue(PackageConfigFiles.isSecret("google.clientSecret") && !PackageConfigFiles.isSecret("suffix"))
        assertEquals(listOf("a"), JarPackages.setConfig("$stem-gone.txt", "a" to "b"))
    }

    @Test
    fun aRequiredFileLeftAsItsTemplateStopsIt() {
        jar(File(pluginDir, name), UpperPackage::class.java, """{"config": [{"file": "k.properties", "template": "key=\n", "description": "the key"}], "env": [{"name": "VEKTOR_TEST_NOT_SET", "required": true}]}""")
        val problem = assertFailsWith<IllegalStateException> { JarPackages.open(name) }.message!!
        for (part in listOf("k.properties: Still its template, fill it in · the key", "VEKTOR_TEST_NOT_SET: Not set and required")) assertTrue(part in problem, problem)
    }

    @Test
    fun whatIsWrittenBesideAJarGoesOverWhatIsInIt() {
        val file = jar(File(pluginDir, name), UpperPackage::class.java, meta)
        assertEquals("META-INF/vektor/package.json in the jar", PackageMetadata.source(file))
        PackageMetadata.addFlag(name, PackageFlag("mine", "green"))
        PackageMetadata.writeSidecar(name, PackageMetadata.sidecar(name)!!.copy(description = "from beside"))
        val read = PackageMetadata.read(file)!!
        assertEquals(listOf("Upper", "from beside", "1.2"), listOf(read.name, read.description, read.version))
        assertEquals(listOf("stable", "mine"), read.flags.map { it.text })
        assertTrue("with $name.package.json over it" in PackageMetadata.source(file)!!)
        assertTrue(PackageMetadata.removeFlag(name, "mine")); assertFalse(PackageMetadata.removeFlag(name, "stable"))
        PackageMetadata.sidecarFile(name).writeText("{ no")
        assertEquals("Upper", PackageMetadata.read(file)!!.name)
        val template = PackageMetadata.writeTemplate(name, "a.B", 21)
        assertEquals("a.B", PackageMetadata.sidecar(name)!!.entry)
        assertTrue(template.isFile)
    }

    @Test
    fun collectionsOfJars() {
        val set = "set $stem"
        PackageCollections.create(set, listOf("a.jar", "a.jar"))
        PackageCollections.add(set, name)
        try {
            assertEquals(listOf("a.jar", name), PackageCollections.find(set)!!.jars)
            assertEquals(listOf(set), PackageCollections.of(name))
            PackageCollections.remove(set, name); PackageCollections.remove("none", name)
            assertEquals(emptyList(), PackageCollections.of(name))
            assertFailsWith<IllegalArgumentException> { PackageCollections.create(" ", emptyList()) }
        } finally { PackageCollections.delete(set) }
        assertNull(PackageCollections.find(set))
    }

    @Test
    fun aJarNamedOnGitHub() {
        assertEquals(GitHubSpec("o/r", "dir/a.jar", "v1"), GitHubSpec.parse("github:o/r/dir/a.jar@v1"))
        assertEquals(GitHubSpec("o/r", "x/a.jar", "main"), GitHubSpec.parse("https://github.com/o/r/blob/main/x/a.jar?raw=true"))
        assertEquals("github:o/r/a.jar" to "a.jar", GitHubSpec.parse("github:o/r/a.jar").let { it.toString() to it!!.fileName })
        for (bad in listOf("a.jar", "github:o/a.jar", "github:o/r/a.zip", "https://github.com/o/r", "https://github.com/o/r/tree/main/a.jar")) assertNull(GitHubSpec.parse(bad), bad)
    }
}
