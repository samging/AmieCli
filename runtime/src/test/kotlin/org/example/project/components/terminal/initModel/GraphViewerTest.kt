package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.conversion.GraphViewer
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.Socket
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The graph viewer's server: what it serves, to whom, and that Netron's page is told to count nothing */
class GraphViewerTest {
    private val dir: File = Files.createTempDirectory("graph-viewer").toFile()
    private val netron = File(dir, "netron").apply {
        mkdirs()
        File(this, "index.html").writeText("""<meta name="version" content="9.4.1"><meta name="date" content="2026-12-18 15:36:29"><script src="index.js"></script>""")
        File(this, "index.js").writeText("js")
    }
    private val models = File(dir, "models").apply { mkdirs() }
    // Windows has no " in a file's name
    private val quote = if (File.separatorChar == '\\') "'" else "\""
    private val model = File(models, "a ${quote}model$quote & more.onnx").apply { writeBytes(ByteArray(100_000) { it.toByte() }) }
    private val client = HttpClient.newHttpClient()

    @AfterTest
    fun cleanup() {
        dir.deleteRecursively()
    }

    private fun get(url: String) = client.send(HttpRequest.newBuilder(URI(url)).build(), HttpResponse.BodyHandlers.ofByteArray())

    @Test
    fun `the page names the model, counts nothing and may ask no other address`() {
        GraphViewer.open(model, netron = netron).use { viewer ->
            val page = get(viewer.url)
            val html = page.body().decodeToString()
            assertTrue("""name="version" content="0.0.0"""" in html && "9.4.1" !in html && "2026-12-18" !in html, html)
            assertTrue("""name="identifier" content="a ${if (quote == "\"") "&quot;model&quot;" else "'model'"} &amp; more.onnx"""" in html, html)
            val policy = page.headers().firstValue("Content-Security-Policy").get()
            assertTrue("default-src 'none'" in policy && "connect-src 'self'" in policy, policy)
            assertTrue("consent=1" in page.headers().firstValue("Set-Cookie").get())
            val data = Regex("""name="file" content="([^"]*)"""").find(html)!!.groupValues[1]
            assertContentEquals(model.readBytes(), get(viewer.url.dropLast(1) + data).body())
            assertEquals("js", get(viewer.url + "index.js").body().decodeToString())
        }
    }

    @Test
    fun `weights beside the model are served, nothing else is`() {
        File(models, "w.onnx_data").writeText("weights")
        File(models, ".hidden").writeText("secret")
        File(dir, "outside").writeText("secret")
        GraphViewer.open(model, netron = netron).use { viewer ->
            assertEquals("weights", get(viewer.url + "data/w.onnx_data").body().decodeToString())
            for (path in listOf("data/.hidden", "data/%2e%2e%2foutside", "data/..%2Foutside", "..%2Foutside", "data/", "data/none", "outside")) assertEquals(404, get(viewer.url + path).statusCode(), path)
        }
    }

    @Test
    fun `a page that points its own name here is refused`() {
        GraphViewer.open(model, netron = netron).use { viewer ->
            Socket("127.0.0.1", URI(viewer.url).port).use { s ->
                s.getOutputStream().write("GET /data/w HTTP/1.1\r\nHost: evil.example:8080\r\nConnection: close\r\n\r\n".toByteArray())
                assertTrue(s.getInputStream().bufferedReader().readLine().contains(" 403"))
            }
        }
    }

    @Test
    fun `a taken port is another when none was asked for, an error when it was`() {
        GraphViewer.open(model, netron = netron).use { first ->
            GraphViewer.open(model, netron = netron).use { second ->
                assertFalse(first.url == second.url)
                assertEquals(listOf(model.name, "${model.name}:${URI(second.url).port}"), listOf(first.name, second.name))
                assertEquals(listOf(first, second), GraphViewer.all)
            }
            assertEquals(listOf(first), GraphViewer.all)
            assertFailsWith<IllegalStateException> { GraphViewer.open(model, URI(first.url).port, netron) }
        }
    }

    @Test
    fun `only the pinned Netron is unpacked, and only its page's files`() {
        val zip = ByteArrayOutputStream().also { out ->
            ZipOutputStream(out).use { z -> for (n in listOf("netron/index.html", "netron/a.js", "netron/server.py", "netron/../evil.js", "x/b.js")) { z.putNextEntry(ZipEntry(n)); z.write(1); z.closeEntry() } }
        }.toByteArray()
        val home = File(dir, "installed/1")
        assertFailsWith<IllegalStateException> { GraphViewer.unpack(zip, home) }
        assertFalse(home.exists())
        GraphViewer.unpack(zip, home, MessageDigest.getInstance("SHA-256").digest(zip).joinToString("") { "%02x".format(it) })
        assertEquals(listOf("a.js", "index.html"), home.list()!!.sorted())
        assertEquals(listOf("1"), home.parentFile.list()!!.toList())
    }
}
