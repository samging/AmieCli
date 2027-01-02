package org.example.project.hub

import com.sun.net.httpserver.HttpServer
import org.example.project.components.terminal.window.controller.pluginEngine.GitHubJars
import org.example.project.components.terminal.window.controller.sourceFile.Datasets
import org.example.project.getDirectory
import vektor.dataset
import vektor.readFile
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** dataset("name") against a GitHub of the test's own */
class DatasetsTest {
    private val name = "test-set-${System.nanoTime()}"
    private val answers = HashMap<String, String>()
    private val asked = CopyOnWriteArrayList<String>()
    private val before = GitHubJars.api
    private val hub = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    private val folder = File(getDirectory().toString(), Datasets.FOLDER)
    private val rows = "text,label\n" + (1..5).joinToString("") { "one $it,a\ntwo $it,b\n" }

    @BeforeTest
    fun serve() {
        hub.createContext("/") { call ->
            val path = call.requestURI.toString().removePrefix("/repos/${Datasets.REPO}/")
            asked += path
            val body = answers[path]?.toByteArray()
            call.sendResponseHeaders(if (body == null) 404 else 200, if (body == null) -1 else body.size.toLong())
            body?.let { b -> call.responseBody.use { it.write(b) } }
            call.close()
        }
        hub.start()
        GitHubJars.api = "http://127.0.0.1:${hub.address.port}"
        at("c0ffee1")
    }

    private fun at(commit: String, train: String = rows, test: String? = "text,label\none more,a\n") {
        answers.clear()
        answers["commits/HEAD"] = commit
        answers["contents/data/$name/train.csv?ref=$commit"] = train
        test?.let { answers["contents/data/$name/test.csv?ref=$commit"] = it }
        answers["contents/data/$name/dataset.json?ref=$commit"] = """{"description": "d", "models": ["m"], "languages": ["en"], "license": "CC0-1.0", "author": "me", "later": 1}"""
        answers["contents/data?ref=$commit"] = """[{"name": "house-commands", "type": "dir"}, {"name": "README.md", "type": "file"}]"""
    }

    @AfterTest
    fun stop() {
        hub.stop(0)
        GitHubJars.api = before
        folder.listFiles { f -> f.name.startsWith(name) }?.forEach { it.delete() }
    }

    @Test
    fun `a set is downloaded once, with its test rows, and again when asked`() {
        val data = dataset(name)
        assertEquals("$name.csv" to 10, data.name to data.rows.size)
        assertEquals("$name-test.csv", data.related?.name)
        val card = File(folder, "$name.json").readText()
        assertTrue("c0ffee1" in card && "CC0-1.0" in card, card)
        val before = asked.size
        assertEquals(10, dataset(name).rows.size)
        assertEquals(before, asked.size, "nothing is asked for a set that is here")
        assertEquals(10, readFile(File("$name.csv"))?.rows?.size, "found by its name, as a model's data is")
        // Changed there: as it was until it is asked for again, and without the test rows it has no more
        at("c0ffee2", rows + "three,a\n", test = null)
        assertEquals(10, dataset(name).rows.size)
        val now = dataset(name, update = true)
        assertEquals(11, now.rows.size)
        assertNull(now.related)
        assertTrue(folder.listFiles()!!.none { it.name.endsWith(".part") })
    }

    @Test
    fun `an unknown set says which there are, and a name is never a path`() {
        assertTrue("it has house-commands" in assertFailsWith<IllegalArgumentException> { dataset("$name-no") }.message!!.also { assertTrue("README" !in it) })
        asked.clear()
        for (wrong in listOf("../secrets", "a/b", "A", "", "a b", "a?ref=x", "x".repeat(65))) assertFailsWith<IllegalArgumentException>(wrong) { dataset(wrong) }
        assertEquals(emptyList(), asked.toList())
    }

    @Test
    fun `without GitHub what is here is still read`() {
        dataset(name)
        hub.stop(0)
        assertEquals(10, dataset(name).rows.size)
        assertTrue("can't be asked" in assertFailsWith<IOException> { dataset(name, update = true) }.message!!)
        assertEquals(10, dataset(name).rows.size)
    }
}
