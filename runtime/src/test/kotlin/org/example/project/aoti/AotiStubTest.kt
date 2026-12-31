package org.example.project.aoti

import vektor.floats
import org.junit.Assume.assumeTrue
import org.example.project.text.TinyOnnx
import org.example.project.text.TinyOnnx.Companion.put
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.aoti.*
import java.io.File
import java.lang.foreign.*
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/**
 * The AOTInductor side with a library of a few lines of C in place of PyTorch's: it doubles its input, fails when told
 * to, and counts the models and results not given back. The cache in front of it, with a shell script for its compiler
 */
class AotiStubTest {
    private val dir = Files.createTempDirectory("aoti").toFile()
    @AfterTest fun clean() { dir.deleteRecursively() }

    private fun pt2(name: String, meta: String? = """{"input_shape": [1, 3], "output_shape": [1, 3]}"""): Path = File(dir, name).apply {
        JarOutputStream(outputStream()).use { out ->
            out.putNextEntry(ZipEntry(if (meta == null) "other.txt" else "model_meta.json")); out.write(meta.orEmpty().toByteArray()); out.closeEntry()
        }
    }.toPath()

    private val library: AotiLibrary by lazy { assumeTrue("no C compiler here", stub != null); AotiLibrary(stub!!) }

    private fun live(): Int = Linker.nativeLinker().downcallHandle(SymbolLookup.libraryLookup(stub!!, Arena.global()).find("stub_live").get(), FunctionDescriptor.of(ValueLayout.JAVA_INT))
        .invokeWithArguments() as Int

    @Test
    fun `a model answers through the library and gives back everything it took`() {
        library
        val before = live()
        val model = library.load(pt2("m.pt2"))
        assertEquals(before + 1, live())
        FloatTensor.of(floatArrayOf(1f, 2f, 3f), 1, 3).use { input ->
            repeat(50) { model.predict(input).use { assertEquals(listOf(2f, 4f, 6f), it.toFloatArray().toList()) } }
            model.newSession().use { s ->
                s.input.copyFrom(floatArrayOf(5f, 0f, 1f))
                assertEquals(listOf(10f, 0f, 2f), s.run().toFloatArray().toList())
            }
            assertEquals(before + 1, live(), "a result was not freed")
            assertTrue("does not match" in assertFailsWith<IllegalArgumentException> { FloatTensor.zeros(1, 2).use(model::predict) }.message!!)
            FloatTensor.zeros(0, 3).use { empty -> model.predict(empty).use { assertEquals(3, it.numel) } }
            input[0] = 666f
            assertEquals("told to fail", assertFailsWith<AotiException> { model.predict(input) }.message)
            assertEquals("told to fail", assertFailsWith<AotiException> { model.allocateOutput().use { model.runInto(input, it) } }.message)
            model.close()
            model.close()
            assertFailsWith<IllegalStateException> { input[0] = 1f; model.predict(input) }
        }
        assertEquals(before, live())
    }

    @Test
    fun `a package that can't be read says why`() {
        library
        assertTrue("model_meta.json missing" in assertFailsWith<AotiException> { library.load(pt2("a.pt2", null)) }.message!!)
        assertTrue("no output_shape" in assertFailsWith<AotiException> { library.load(pt2("b.pt2", """{"input_shape":[]}""")) }.message!!)
        assertTrue("won't load" in assertFailsWith<AotiException> { library.load(pt2("refused.pt2")) }.message!!)
        assertFailsWith<IllegalArgumentException> { library.load(pt2("m.pt2"), 0) }
        assertTrue("missing symbol" in assertFailsWith<AotiException> { AotiLibrary(other!!) }.message!!)
    }

    @Test
    fun `a bundle's package opens by its name, answers labels and refuses after its close`() {
        library
        val property = System.getProperty("aoti.ffi.lib")
        val before = live()
        try {
            System.setProperty("aoti.ffi.lib", stub.toString())
            assertSame(AotiLibrary.default(), AotiLibrary.default(), "the library is loaded once")
            pt2("m.pt2")
            dir.put("config.json", """{"id2label":{"0":"on","1":"off","2":"dim"}}""")
            dir.put(BundledAoti.FILE_NAME, BundledAoti.encode(BundledAoti.Manifest(models = mapOf("lamp" to BundledAoti.Model("m.pt2", "config.json"), "gone" to BundledAoti.Model("none.pt2")))))
            BundledAoti.install(dir)
            val m = assertIs<AotiAttempt.Opened>(AotiModels.tryOpen(" lamp ")).model
            assertTrue(m.inference("1 2 3").first().startsWith("dim"), m.inference("1 2 3").toString())
            assertEquals(listOf(2f, 0f, 0f), m.run(floatArrayOf(1f, 0f, 0f)).getValue("output").floats().toList())
            assertEquals(listOf(1L, 3L) to listOf(1L, 3L), m.inputs.single().shape to m.outputs.single().shape)
            assertEquals(listOf("on", "off", "dim"), (m.getStatus() as Map<*, *>)["labels"])
            assertTrue("takes 3 values" in assertFailsWith<IllegalArgumentException> { m.run(FloatArray(2)) }.message!!)
            assertEquals(4 to false, m.runs to m.busy)
            m.close()
            m.close()
            assertTrue("is closed" in assertFailsWith<IllegalStateException> { m.run(FloatArray(3)) }.message!!)
            assertTrue("none.pt2 can't be loaded" in assertIs<AotiAttempt.Refused>(AotiModels.tryOpen("gone")).reason)
            assertEquals(before, live())
        } finally {
            if (property == null) System.clearProperty("aoti.ffi.lib") else System.setProperty("aoti.ffi.lib", property)
            BundledAoti.install(File(dir, "nothing here"))
        }
        assertNull(BundledAoti.entry("lamp"))
    }

    @Test
    fun `a graph aoti can't take is refused with the reason, and one looked at stays known`() {
        assertSame(AotiAttempt.NotOnnx, AotiModels.tryOpen("no-such-model-anywhere"))
        assertSame(AotiAttempt.NotOnnx, AotiModels.tryOpen(File(dir, "gone.onnx").path))
        fun refused(name: String, bytes: ByteArray) = dir.put(name, bytes).path.let { p -> assertIs<AotiAttempt.Refused>(AotiModels.tryOpen(p)).reason.also { assertEquals(it, (AotiModels.tryOpen(p) as AotiAttempt.Refused).reason) } }
        assertTrue("inputs and" in refused("two.onnx", TinyOnnx.decoder()))
        assertTrue("not float32" in refused("ids.onnx", TinyOnnx().apply { input("a", TinyOnnx.INT64, 1, 3); node("Cast", listOf("a"), "b", "to" to 1L); output("b", TinyOnnx.FLOAT, 1, 3) }.bytes()))
        assertTrue("[1, n] vector" in refused("open.onnx", TinyOnnx().apply { input("a", TinyOnnx.FLOAT, 1, 3, 4); node("Identity", listOf("a"), "b"); output("b", TinyOnnx.FLOAT, 1, 3, 4) }.bytes()))
        assertTrue("[1, classes]" in refused("flat.onnx", TinyOnnx().apply { input("a", TinyOnnx.FLOAT, 1, 3); longs("axes", 2); node("Unsqueeze", listOf("a", "axes"), "b"); output("b", TinyOnnx.FLOAT, 1, 3, 1) }.bytes()))
        assertTrue("can't be read" in refused("broken.onnx", ByteArray(20) { 7 }))
    }

    private fun compiler(body: String): Path = File(dir, "compiler").apply { mkdirs() }.put("onnx_aoti.py", body).toPath()
    private val sh = Path.of("/bin/sh")
    private val works = """while [ $# -gt 0 ]; do case $1 in --input) i=$2;; --output) o=$2;; --program) p=$2;; esac; shift 2; done
        |echo run >> "$(dirname "$0")/runs"
        |cp "@i" "@o"; cp "@i" "@p"
        |""".trimMargin().replace('@', '$')

    @Test
    fun `a graph is compiled once for its content, however many ask, and again when it changes`() {
        assumeTrue(Files.isExecutable(sh))
        library
        val cache = File(dir, "cache").toPath()
        val script = compiler(works)
        val onnx = pt2("model.onnx")
        fun open() = library.loadOnnx(onnx, cacheDir = cache, pythonBin = sh, compilerScript = script).use { it.inputNumel }
        val answers = AtomicInteger()
        (1..6).map { Thread { if (open() == 3L) answers.incrementAndGet() }.apply { start() } }.forEach { it.join(30_000) }
        assertEquals(6, answers.get())
        fun runs() = File(script.parent.toFile(), "runs").readLines().size
        assertEquals(1, runs())
        // A copy of it elsewhere has the same content; another shape is another program
        val copy = File(dir, "copy.onnx").toPath().also { Files.copy(onnx, it) }
        assertEquals(OnnxCache.cacheKey(onnx, null, AotiDtype.FLOAT32, script, cache), OnnxCache.cacheKey(copy, null, AotiDtype.FLOAT32, script, cache))
        library.loadOnnx(onnx, longArrayOf(1, 3), AotiDtype.FLOAT16, cacheDir = cache, pythonBin = sh, compilerScript = script).close()
        assertEquals(2, runs())
        File(dir, "model.onnx.data").writeText("weights")
        open()
        assertEquals(3, runs())
        val key = cache.resolve("export.pt2")
        OnnxCache.compileForExport(onnx, key, "k", sh, script)
        assertTrue(Files.isRegularFile(key) && Files.isRegularFile(OnnxCache.programOf(key)))
        assertTrue(cache.toFile().list()!!.none { ".tmp." in it || it.endsWith(".log") }, "a temporary file was left: ${cache.toFile().list()!!.toList()}")
    }

    @Test
    fun `a compiler that fails, writes nothing or isn't there leaves nothing behind`() {
        assumeTrue(Files.isExecutable(sh))
        library
        val cache = File(dir, "cache").toPath()
        val onnx = pt2("model.onnx")
        fun fails(python: Path, script: Path) = assertFails { library.loadOnnx(onnx, cacheDir = cache, pythonBin = python, compilerScript = script) }.message!!
        val said = fails(sh, compiler("echo no such operator; exit 3"))
        assertTrue("exit code 3" in said && "no such operator" in said, said)
        assertTrue("exit code 0" in fails(sh, compiler("true")))
        assertTrue("could not start Python" in fails(Path.of("/no/python"), compiler("true")))
        assertTrue("Compiler script not found" in fails(sh, compiler("true").resolveSibling("gone.py")))
        assertTrue("not found" in assertFailsWith<IllegalArgumentException> { library.loadOnnx(Path.of("/no.onnx"), cacheDir = cache) }.message!!)
        assertEquals(listOf("index.tsv"), cache.toFile().list()!!.toList())
    }

    @Test
    fun `the same text is hashed from its index the second time`() {
        val cache = File(dir, "cache").toPath()
        val file = File(dir, "x.onnx").apply { writeBytes(ModelFixtures.denseOnnx()) }.toPath()
        val hash = OnnxCache.contentHash(file, cache)
        assertEquals(hash, OnnxCache.contentHash(file, cache))
        assertEquals(1, Files.readAllLines(cache.resolve("index.tsv")).size)
        assertTrue(OnnxCache.defaultCacheDir().toString().isNotEmpty() && OnnxCache.defaultPythonBin().toString().isNotEmpty() && OnnxCache.defaultCompilerScript().toString().endsWith(".py"))
    }

    private companion object {
        // For this JVM: cc builds for whatever started it, which under Rosetta is the other architecture
        private val arch = if (!System.getProperty("os.name").startsWith("Mac")) emptyList() else listOf("-arch", if (System.getProperty("os.arch") == "aarch64") "arm64" else "x86_64")
        private fun built(name: String, code: String): Path? {
            val at = Files.createTempDirectory("aoti-stub").toFile().apply { deleteOnExit() }
            val source = File(at, "$name.c").apply { writeText(code); deleteOnExit() }
            val out = File(at, System.mapLibraryName(name)).apply { deleteOnExit() }
            return runCatching {
                val cc = ProcessBuilder(listOf("cc") + arch + listOf("-shared", "-fPIC", "-o", out.path, source.path)).redirectErrorStream(true).redirectOutput(File(at, "log").apply { deleteOnExit() }).start()
                out.toPath().takeIf { cc.waitFor(60, TimeUnit.SECONDS) && cc.exitValue() == 0 }
            }.getOrNull()
        }
        val other: Path? by lazy { built("other", "int nothing(void) { return 0; }") }
        val stub: Path? by lazy { built("stub", """
            #include <stdlib.h>
            #include <string.h>
            static int live = 0; static const char* error = "";
            typedef struct { float* data; long long n; long long* shape; long long dims; void* raw; } View;
            typedef struct { float data[16]; long long shape[4]; } Raw;
            int stub_live(void) { return live; }
            void* aoti_load(const char* path, long long runners) { if (strstr(path, "refused")) { error = "it won't load"; return 0; } live++; return malloc(8); }
            void aoti_free(void* m) { live--; free(m); }
            int aoti_run_into(void* m, float* in, long long n, long long* s, long long d, float* out, long long k) {
                if (in[0] == 666) { error = "told to fail"; return 1; } for (long long i = 0; i < k; i++) out[i] = in[i] * 2; return 0; }
            int aoti_run_view(void* m, float* in, long long n, long long* s, long long d, View* v) {
                if (in[0] == 666) { error = "told to fail"; return 1; } Raw* r = malloc(sizeof(Raw)); live++;
                for (long long i = 0; i < n; i++) r->data[i] = in[i] * 2; for (long long i = 0; i < d; i++) r->shape[i] = s[i];
                v->data = r->data; v->n = n; v->shape = r->shape; v->dims = d; v->raw = r; return 0; }
            void aoti_result_free(void* r) { live--; free(r); }
            long long aoti_last_error(char* b, long long n) { long long k = strlen(error); memcpy(b, error, k + 1); return k; }
        """.trimIndent()) }
    }
}
