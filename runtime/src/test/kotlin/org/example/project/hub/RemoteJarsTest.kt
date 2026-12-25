package org.example.project.hub

import com.sun.net.httpserver.HttpServer
import org.example.project.components.terminal.window.controller.envBuilder.MavenCentral
import org.example.project.components.terminal.window.controller.pluginEngine.*
import org.example.project.components.terminal.packages.UpperPackage
import org.example.project.getDirectory
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** Package jars of GitHub and packages of Maven Central, asked of a server on this machine that answers as they do */
class RemoteJarsTest {
    private class Answer(val status: Int, val body: ByteArray, val headers: Map<String, String> = emptyMap())
    private val answers = HashMap<String, Answer>()
    private val asked = CopyOnWriteArrayList<Pair<String, String?>>()
    private val accepted = CopyOnWriteArrayList<String>()
    private fun server() = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/") { e ->
            val at = e.requestURI.toString()
            accepted += e.requestHeaders.getFirst("Accept").orEmpty()
            asked += at to e.requestHeaders.getFirst("Authorization")
            val raw = e.requestHeaders.getFirst("Accept")?.takeIf { it.endsWith(".raw") }?.let { answers["$at raw"] }
            val a = raw ?: answers[at] ?: answers.entries.firstOrNull { it.key.endsWith("*") && at.startsWith(it.key.dropLast(1)) }?.value ?: Answer(404, ByteArray(0))
            a.headers.forEach { (k, v) -> e.responseHeaders.add(k, v) }
            e.sendResponseHeaders(a.status, if (a.body.isEmpty()) -1 else a.body.size.toLong())
            e.responseBody.use { it.write(a.body) }
        }
        start()
    }
    private val hub = server()
    private val elsewhere = server()
    private val stem = "remote-${System.nanoTime()}"
    private val name = "$stem.jar"
    private val plugins = File(getDirectory().toString(), "pluginDir").apply { mkdirs() }
    private val settings = File(getDirectory().toString(), "github.json")
    private val bytes = java.io.ByteArrayOutputStream().also { o -> JarOutputStream(o).use { 
        val path = UpperPackage::class.java.name.replace('.', '/') + ".class"
        it.putNextEntry(ZipEntry(path)); it.write(UpperPackage::class.java.classLoader.getResourceAsStream(path)!!.readBytes()); it.closeEntry()
    } }.toByteArray()
    private val before = GitHubJars.api to MavenCentral.search

    @BeforeTest fun start() {
        GitHubJars.api = "http://127.0.0.1:${hub.address.port}"
        MavenCentral.search = "http://127.0.0.1:${hub.address.port}/maven"
        settings.writeText("""{"repos":["me/jars"],"token":"t0ken"}""")
    }
    @AfterTest fun stop() {
        GitHubJars.api = before.first
        MavenCentral.search = before.second
        hub.stop(0); elsewhere.stop(0)
        settings.delete()
        plugins.listFiles { f -> f.name.startsWith(stem) }?.forEach { it.deleteRecursively() }
    }

    private fun item(sha: String, at: String = name) = """{"name":"$at","path":"lib/$at","type":"file","size":${bytes.size},"sha":"$sha","url":"x"}"""
    private fun offered(sha: String = "s1") {
        answers["/repos/me/jars/contents/lib/$name"] = Answer(200, item(sha).toByteArray())
        answers["/repos/me/jars/contents/"] = Answer(200, "[${item(sha)},{\"name\":\"docs\",\"path\":\"docs\",\"type\":\"dir\"},${item("x", "read.me")}]".toByteArray())
        answers["/repos/me/jars/releases/latest"] = Answer(200, """{"tag_name":"v1","assets":[{"id":7,"name":"$stem-r.jar","url":"${GitHubJars.api}/asset/7"},{"id":8,"name":"notes.txt","url":"u"}]}""".toByteArray())
    }
    private fun raw() { answers["/repos/me/jars/contents/lib/$name raw"] = Answer(200, bytes) }
    private val spec = GitHubSpec("me/jars", "lib/$name")

    @Test
    fun `a jar is named by its repository, path and revision, or its page`() {
        assertEquals(GitHubSpec("a/b", "c/d.jar", "v1"), GitHubSpec.parse("github:a/b/c/d.jar@v1"))
        assertEquals("github:a/b/d.jar", GitHubSpec.parse(" GitHub://a/b/d.jar@ ").toString())
        assertEquals(GitHubSpec("a/b", "c/d.jar", "main"), GitHubSpec.parse("https://github.com/a/b/blob/main/c/d.jar?raw=true"))
        for (bad in listOf("a.jar", "github:a/b", "github:a/b/c.txt", "https://github.com/a/b", "https://github.com/a/b/tree/main/c.jar")) assertNull(GitHubSpec.parse(bad), bad)
    }

    @Test
    fun `the jars of the repositories are listed once in a while, folders and other files left out`() {
        offered()
        val jars = GitHubJars.available(refresh = true)
        assertEquals(listOf(name to null, "$stem-r.jar" to "v1"), jars.map { it.name to it.release })
        val calls = asked.size
        assertEquals(jars, GitHubJars.available())
        assertEquals(calls, asked.size, "the list is kept")
        assertTrue(asked.all { it.second == "Bearer t0ken" })
        answers.clear()
        assertEquals(emptyList(), GitHubJars.available(refresh = true))
    }

    /** A release's file is on another host, which must never be told the token */
    @Test
    fun `the token goes to GitHub only, not to where it redirects`() {
        offered()
        answers["/asset/7"] = Answer(302, ByteArray(0), mapOf("Location" to "http://127.0.0.1:${elsewhere.address.port}/file"))
        answers["/file"] = Answer(200, bytes)
        val file = assertNotNull(GitHubJars.fetch("$stem-r.jar").also { GitHubJars.available(refresh = true) } ?: GitHubJars.fetch("$stem-r.jar"))
        assertContentEquals(bytes, file.readBytes())
        assertEquals(listOf<String?>(null), asked.filter { it.first == "/file" }.map { it.second }.distinct())
        assertNull(GitHubJars.fetch("nobody.jar"))
        answers["/loop"] = Answer(302, ByteArray(0), mapOf("Location" to "${GitHubJars.api}/loop"))
        fun jar(at: String) = GitHubJar("me/jars", name, name, 1, "1", "${GitHubJars.api}/$at", "p")
        assertTrue("too many redirects" in assertFailsWith<IOException> { GitHubJars.download(jar("loop")) }.message!!)
        answers["/nowhere"] = Answer(302, ByteArray(0))
        assertTrue("without a Location" in assertFailsWith<IOException> { GitHubJars.download(jar("nowhere")) }.message!!)
        assertTrue("answered nothing" in assertFailsWith<IOException> { GitHubJars.download(jar("gone")) }.message!!)
    }

    @Test
    fun `a refusal of GitHub says what to do about it`() {
        fun said(answer: Answer): String { answers["/repos/me/jars/contents/lib/$name"] = answer; return assertFailsWith<IOException> { GitHubJars.find(spec) }.message!! }
        assertTrue("refused the token" in said(Answer(401, ByteArray(0))))
        assertTrue("rate limit is used up" in said(Answer(403, ByteArray(0), mapOf("x-ratelimit-remaining" to "0"))))
        assertTrue("answered 429" in said(Answer(429, ByteArray(0))))
        assertTrue("answered 500" in said(Answer(500, ByteArray(0))))
        assertTrue("no such file in me/jars" in said(Answer(404, ByteArray(0))))
    }

    @Test
    fun `a jar is taken once, taken again when it changed, and never over another's`() {
        offered()
        raw()
        fun downloads() = accepted.count { it.endsWith(".raw") }
        val file = GitHubJars.resolve(spec)
        assertContentEquals(bytes, file.readBytes())
        assertEquals("s1" to "me/jars", JarPackages.origin(name)!!.let { it.sha to it.repo })
        assertEquals(file, GitHubJars.resolve(spec))
        assertEquals(1, downloads(), "the one that is there is the one in the repository")
        offered("s2")
        GitHubJars.resolve(spec)
        assertEquals(2, downloads())
        // Offline, the copy that is there goes on
        answers["/repos/me/jars/contents/lib/$name"] = Answer(500, ByteArray(0))
        assertEquals(file, GitHubJars.resolve(spec))
        // The same file name of another repository
        offered()
        answers["/repos/other/jars/contents/lib/$name"] = Answer(200, item("s9").toByteArray())
        assertTrue("already has a different" in assertFailsWith<IllegalStateException> { GitHubJars.resolve(spec.copy(repo = "other/jars")) }.message!!)
        answers["/repos/other/jars/contents/lib/$name"] = Answer(200, item(GitHubJars.blobSha(file)).toByteArray())
        assertEquals(file, GitHubJars.resolve(spec.copy(repo = "other/jars")))
        assertEquals("other/jars", JarPackages.origin(name)!!.repo)
    }

    @Test
    fun `the settings are written the first time, and a damaged file says so and is left`() {
        settings.delete()
        assertEquals(GitHubSettings(), GitHubJars.settings())
        assertTrue(settings.isFile)
        settings.writeText("{ broken")
        assertEquals(GitHubSettings(), GitHubJars.settings())
        assertEquals("{ broken", settings.readText())
        val file = File(plugins, "$stem.txt").apply { writeText("hello\n") }
        assertEquals("ce013625030ba8dba906f756967f9e9ca394464a", GitHubJars.blobSha(file), "git's own hash of hello")
    }

    private fun docs(vararg docs: String) = Answer(200, """{"response":{"docs":[${docs.joinToString(",")}]}}""".toByteArray())

    @Test
    fun `a package search puts the well known and the exact first, each once`() {
        answers["/maven*"] = docs(
            """{"g":"com.rare","a":"gson-extras","latestVersion":"1","ec":[".jar"]}""", """{"g":"com.google.code.gson","a":"gson","latestVersion":"2.11.0","p":"jar","timestamp":1700000000000,"ec":[".jar",".pom"]}""",
            """{"g":"com.google.code.gson","a":"gson-parent","latestVersion":"2.11.0","ec":[".pom"]}""", """{"g":"x","a":"gson-jvm","v":"3"}""", """{"g":"x"}""", """{"a":"x"}""", """{"g":"x","a":"y"}""")
        val hits = MavenCentral.search(" gson ")
        assertEquals("com.google.code.gson:gson:2.11.0", hits.first().coordinate)
        assertEquals(4, hits.size)
        assertNotNull(hits.first().updated)
        assertFalse(hits.single { it.artifact == "gson-parent" }.hasJar)
        assertEquals(3, asked.size)
        assertEquals(1, MavenCentral.search("gson", rows = 1).size)
    }

    @Test
    fun `a group or a coordinate lists versions, the newest first, and a failure is one`() {
        answers["/maven*"] = docs(*listOf("1.9", "1.10", "1.2").map { """{"g":"g","a":"a","v":"$it"}""" }.toTypedArray(), """{"g":"g","a":"b","latestVersion":"1"}""")
        assertEquals(listOf("g:a:1.10", "g:a:1.9", "g:a:1.2", "g:b:1"), MavenCentral.search("g:a").map { it.coordinate })
        assertTrue("core=gav" in asked.last().first)
        MavenCentral.search("g:")
        assertFalse("core=gav" in asked.last().first)
        answers["/maven*"] = Answer(200, "{}".toByteArray())
        assertEquals(emptyList(), MavenCentral.search("g:a"))
        answers["/maven*"] = Answer(503, ByteArray(0))
        assertTrue("returned 503" in assertFailsWith<IOException> { MavenCentral.search("g:a") }.message!!)
    }
}
