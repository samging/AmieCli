package org.example.project.engines

import com.sun.net.httpserver.HttpServer
import org.example.project.components.terminal.window.controller.export.ScriptExporter
import org.example.project.components.terminal.window.controller.modelLoaders.WebGpuPlugin
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.test.*

/** ONNX Runtime's GPU for Linux and Windows is downloaded once, and only the file expected is taken */
class WebGpuPluginTest {
    private val dir = Files.createTempDirectory("webgpu-plugin").toFile()
    private val root = File(dir, "ort")
    private val asked = AtomicInteger()
    private var served = ByteArray(0)
    private val said = mutableListOf<String>()
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/wheel") { asked.incrementAndGet(); it.sendResponseHeaders(200, served.size.toLong()); it.responseBody.use { out -> out.write(served) } }
        createContext("/gone") { it.sendResponseHeaders(404, -1); it.close() }
        start()
    }

    @AfterTest fun clean() {
        server.stop(0)
        dir.deleteRecursively()
    }

    private fun zip(vararg files: Pair<String, String>) = ByteArrayOutputStream().also { out ->
        ZipOutputStream(out).use { zip -> files.forEach { (name, text) -> zip.putNextEntry(ZipEntry(name)); zip.write(text.toByteArray()); zip.closeEntry() } }
    }.toByteArray()

    private fun wheel(bytes: ByteArray, path: String = "wheel", sum: String = ScriptExporter.sha256(dir.resolve("sum").apply { writeBytes(bytes) })): WebGpuPlugin.Wheel {
        served = bytes
        return WebGpuPlugin.Wheel("http://127.0.0.1:${server.address.port}/$path", sum, 1, "libwebgpu.so")
    }

    private fun fetched(wheel: WebGpuPlugin.Wheel?) = WebGpuPlugin.fetched(root, "linux-x64", wheel) { synchronized(said) { said += it } }
    private val whole = zip("onnxruntime_ep_webgpu/libwebgpu.so" to "library", "onnxruntime_ep_webgpu/D3D12/core.dll" to "core", "x.dist-info/licenses/LICENSE" to "MIT", "x.dist-info/RECORD" to "list")

    @Test
    fun `it is downloaded once, with what lies beside it and its license`() {
        val wheel = wheel(whole)
        val library = fetched(wheel)
        assertEquals("library", library.readText())
        assertEquals(listOf("D3D12/core.dll", "libwebgpu.so", "licenses/LICENSE"), library.parentFile.walk().filter { it.isFile }.map { it.relativeTo(library.parentFile).invariantSeparatorsPath }.sorted().toList())
        assertEquals(library, fetched(wheel))
        assertEquals(1, asked.get())
        assertEquals(1, said.size, "said once, before it is downloaded: $said")
        assertEquals(listOf(library.parentFile.name), root.list()!!.toList(), "nothing else is left")
    }

    @Test
    fun `another file than the one expected is refused, and nothing stays`() {
        assertContains(assertFailsWith<IllegalStateException> { fetched(wheel(whole, sum = "0".repeat(64))) }.message!!, "isn't the file expected")
        assertContains(assertFailsWith<IllegalStateException> { fetched(wheel(zip("onnxruntime_ep_webgpu/other.so" to "x"))) }.message!!, "holds no libwebgpu.so")
        assertContains(assertFailsWith<IllegalStateException> { fetched(wheel(zip("onnxruntime_ep_webgpu/../../../out.so" to "x"))) }.message!!, "leads out of its folder")
        assertEquals(emptyList(), root.list()!!.toList())
        assertFalse(File(dir, "out.so").exists())
    }

    @Test
    fun `without a network it says how to give the library`() {
        assertContains(assertFailsWith<IOException> { fetched(wheel(whole, path = "gone")) }.message!!, "-Dvektor.webgpu.lib=")
        val wheel = wheel(whole)
        server.stop(0)
        assertContains(assertFailsWith<IOException> { fetched(wheel) }.message!!, "-Dvektor.webgpu.lib=")
        assertContains(assertFailsWith<IllegalStateException> { fetched(null) }.message!!, "no GPU support for linux-x64")
    }

    @Test
    fun `several that want it at the same moment all get it`() {
        val wheel = wheel(whole)
        Executors.newFixedThreadPool(4).use { pool ->
            pool.invokeAll(List(4) { Callable { fetched(wheel).readText() } }).forEach { assertEquals("library", it.get()) }
        }
        assertEquals(1, root.list()!!.size)
    }

    @Test
    fun `without Vulkan on Linux it says what to install`() {
        val said = "EP_FAIL : webgpu_context.cc:302 onnxruntime::webgpu::WebGpuContext::Initialize(...) Failed to get a WebGPU adapter"
        assertContains(WebGpuPlugin.hint(said, "linux-x64"), "libvulkan1")
        assertEquals("", WebGpuPlugin.hint(said, "win-x64"))
        assertEquals("", WebGpuPlugin.hint("no such file", "linux-x64"))
    }

    @Test
    fun `every system ONNX Runtime's jar has a library for has its GPU`() {
        assertEquals(setOf("linux-x64", "linux-aarch64", "win-x64"), WebGpuPlugin.wheels.keys)
        WebGpuPlugin.wheels.values.forEach { assertTrue(WebGpuPlugin.VERSION in it.url && it.sha256.length == 64, it.url) }
    }
}
