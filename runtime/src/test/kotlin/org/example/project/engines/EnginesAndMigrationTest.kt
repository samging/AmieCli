package org.example.project.engines

import org.example.project.amp.ModelFolders
import org.example.project.amp.ModelsMigration
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.window.controller.modelLoaders.imported.*
import org.example.project.settings.AmpFiles
import org.example.project.text.TinyOnnx.Companion.put
import java.io.File
import java.net.UnknownHostException
import java.nio.file.Files
import kotlin.test.*

class EnginesAndMigrationTest {
    private val amp = Files.createTempDirectory("amp").toFile().canonicalFile
    private val folders = ModelFolders(amp)
    @AfterTest fun clean() { amp.setWritable(true); amp.deleteRecursively() }

    private fun run() = ModelsMigration.run(folders) { _, _ -> }

    @Test
    fun `models of the folders before are moved once, and nothing is lost when both are there`() {
        ModelFolders.Kind.entries.forEach { File(amp, it.old).put("m/file.txt", it.label) }
        val said = run()
        assertEquals(3, said.count { "moved the" in it }, said.toString())
        ModelFolders.Kind.entries.forEach { k -> assertEquals(k.label, File(amp, "${k.new}/m/file.txt").readText()); assertFalse(File(amp, k.old).exists()) }
        assertEquals(emptyList(), run().filter { "moved" in it })
        File(amp, "modules").put("other/file.txt", "kept")
        assertTrue(run().any { "are in both" in it })
        assertEquals("kept", File(amp, "modules/other/file.txt").readText())
        // An empty new folder is no reason to leave the old one where it is
        File(amp, "models/intents").deleteRecursively(); File(amp, "models/intents").mkdirs()
        assertTrue(run().any { "moved the intent models" in it })
        assertEquals("kept", File(amp, "models/intents/other/file.txt").readText())
    }

    @Test
    fun `imported models go to the folder of their type, and what can't go stays readable`() {
        val dense = ModelFixtures.denseOnnx()
        File(folders.imported, "a").put("model.onnx", dense)
        File(folders.imported, "odd").put("notes.txt", "x")
        File(folders.imported, "twice").put("model.onnx", dense)
        File(folders.typeDir(ModelFolders.ModelType.ofWord("onnx")!!), "twice").put("model.onnx", dense)
        val said = run()
        assertTrue(said.any { "a is" in it && "moved to" in it }, said.toString())
        assertTrue(said.any { "odd has no model of a type" in it } && said.any { "twice stays" in it })
        assertNotNull(folders.typedDir("a"))
        assertTrue(File(folders.imported, "twice/model.onnx").isFile)
        assertNull(ModelSort.typeOf(File(amp, "gone")))
        assertIs<ModelSort.Sorted.Unknown>(ModelSort.sort(folders, File(folders.imported, "odd")))
        File(folders.imported, "locked").put("model.onnx", dense)
        val type = folders.typeDir(ModelFolders.ModelType.ofWord("onnx")!!)
        // Windows has no folder that takes no files, and root may write in any
        type.setWritable(false)
        if (!java.nio.file.Files.isWritable(type.toPath())) try { assertIs<ModelSort.Sorted.Failed>(ModelSort.sort(folders, File(folders.imported, "locked"))); assertTrue(File(folders.imported, "locked/model.onnx").isFile) } finally { type.setWritable(true) }
        else type.setWritable(true)
    }

    @Test
    fun `the speech package is told where its models are, unless it reads others`() {
        assertFalse(ModelsMigration.settleSpeechSetting(folders))
        File(amp, "models/speech").mkdirs()
        assertFalse(ModelsMigration.settleSpeechSetting(folders))
        val file = File(amp, "pluginDir/config/speech").put("speech.properties", "voice=a\nmodels = /gone\n")
        assertTrue(ModelsMigration.settleSpeechSetting(folders))
        assertEquals(listOf("voice=a", "models=${File(amp, "models/speech").absoluteFile.invariantSeparatorsPath}"), file.readLines())
        assertFalse(ModelsMigration.settleSpeechSetting(folders))
        file.writeText("voice=b\n")
        assertTrue(ModelsMigration.settleSpeechSetting(folders))
        assertTrue(file.readText().startsWith("voice=b\nmodels="))
    }

    @Test
    fun `empty folders are pruned and a deletion takes nothing beside it`() {
        amp.put("a/b/c/file.txt", "1"); amp.put("keep/file.txt", "2"); File(amp, "x/y/z").mkdirs()
        assertTrue(AmpFiles.delete(amp, File(amp, "a/b/c/file.txt")))
        assertEquals(listOf("keep"), amp.list()!!.toList())
        assertFalse(AmpFiles.delete(amp, File(amp, "gone")))
        assertEquals(emptyList(), AmpFiles.pruneEmptyFolders(File(amp, "none")))
        assertEquals(listOf("5 B", "1.5 KB", "2.0 MB"), listOf(5L, 1536L, 2L shl 20).map(AmpFiles::size))
    }

    @Test
    fun `an engine is there, missing, or without natives for a system`() {
        val pi = Platform.of("Linux", "arm64")
        val old = Platform.of("Mac OS X", "x86_64")
        assertEquals(listOf("Linux arm64", "macOS x86-64", "Windows x86-64", "freebsd riscv"), listOf(pi, old, Platform.of("Windows 11", "amd64"), Platform.of("FreeBSD", "riscv")).map { it.toString() })
        assertNull(ModelEngines.missing(ModelFormat.ONNX))
        assertNull(ModelEngines.missing(ModelFormat.TORCHSCRIPT, pi) { true })
        assertTrue("no natives for macOS x86-64" in ModelEngines.missing(ModelFormat.TORCHSCRIPT, old) { true }!!)
        assertNull(ModelEngines.missing(ModelFormat.TENSORFLOW, old) { true })
        assertTrue("no natives" in ModelEngines.missing(ModelFormat.TENSORFLOW, Platform("bsd", "x")) { true }!!)
        assertTrue("not supported yet" in ModelEngines.missing(ModelFormat.SAFETENSORS)!! && "initModelOptimized" in ModelEngines.missing(ModelFormat.GGUF)!! && "no TFLite engine" in ModelEngines.missing(ModelFormat.TFLITE)!!)
        listOf(ModelFormat.COREML, ModelFormat.AOTI, ModelFormat.TORCHSCRIPT, ModelFormat.TENSORFLOW).forEach { f -> assertTrue("this build has no" in ModelEngines.missing(f, pi) { false }!!) }
        assertEquals(listOf(true, false, false), listOf(ModelFormat.ONNX, ModelFormat.TFLITE, ModelFormat.GGUF).map(ModelEngines::inBuild))
        assertEquals("PyTorch" to null, ModelEngines.djlEngine(ModelFormat.TORCHSCRIPT) to ModelEngines.djlEngine(ModelFormat.GGUF))
    }

    @Test
    fun `the natives of an engine are known once they are on the machine`() {
        assertNull(ModelEngines.download(ModelFormat.ONNX))
        for (p in listOf(Platform("mac", "aarch64"), Platform("linux", "aarch64"), Platform("linux", "x86_64"), Platform("windows", "x86_64")))
            assertTrue("MB compressed" in ModelEngines.download(ModelFormat.TORCHSCRIPT, p)!! && "MB compressed" in ModelEngines.download(ModelFormat.TENSORFLOW, p)!!)
        val none = { _: String -> null }
        assertFalse(ModelEngines.cached(ModelFormat.TORCHSCRIPT, amp, none))
        File(amp, "pytorch/2.5.1-cpu").put("lib.so", "x")
        assertTrue(ModelEngines.cached(ModelFormat.TORCHSCRIPT, amp, none))
        assertTrue(ModelEngines.cached(ModelFormat.TENSORFLOW, amp) { "/lib" } && ModelEngines.cached(ModelFormat.ONNX, amp, none))
        assertEquals(File("/c"), ModelEngines.cacheDir { if (it == "DJL_CACHE_DIR") "/c" else null })
        assertEquals(File("/e"), ModelEngines.cacheDir { if (it == "ENGINE_CACHE_DIR") "/e" else "/c" })
        assertEquals(".djl.ai", ModelEngines.cacheDir(none).name)
    }

    @Test
    fun `a failure to open says whether it was the network, the system or the file`() {
        val offline = ModelEngines.explain(ModelFormat.TORCHSCRIPT, IllegalStateException("no", UnknownHostException("publish.djl.ai")), cached = false)
        assertTrue("could not be downloaded" in offline && "PYTORCH_LIBRARY_PATH" in offline)
        assertTrue("could not open it: no: publish.djl.ai" in ModelEngines.explain(ModelFormat.TORCHSCRIPT, IllegalStateException("no", UnknownHostException("publish.djl.ai")), cached = true))
        assertTrue("has no natives for" in ModelEngines.explain(ModelFormat.TENSORFLOW, RuntimeException("No engine matches your operating system"), cached = true))
        assertTrue(ModelEngines.explain(ModelFormat.TENSORFLOW, RuntimeException(), cached = true).endsWith("RuntimeException"))
    }
}
