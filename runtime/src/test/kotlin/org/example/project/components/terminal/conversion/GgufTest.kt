package org.example.project.components.terminal.conversion

import kotlin.test.assertContentEquals
import org.example.project.components.terminal.window.controller.runtime.TensorDecoder
import vektor.tensorOf
import vektor.longs
import vektor.TensorSpec
import vektor.InteractionModel
import ai.onnxruntime.OnnxTensor
import modelrt.convert.PteBackend
import modelrt.verify.Verification
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initModelOptimized.InitModelOptimized
import org.example.project.components.terminal.initModelOptimized.Optimized
import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfListing
import org.example.project.components.terminal.window.controller.runtime.TextSetup
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class GgufTest {
    private val tmp = Files.createTempDirectory("gguf").toFile().also { it.deleteOnExit() }
    private fun file(path: String) = File(tmp, path).also { it.parentFile.mkdirs(); it.writeBytes(ByteArray(16)) }

    private fun picked(vararg names: String) = HfListing.fromRepoFiles(names.map { HfFile(it, 100) }).defaultPick()?.main?.path

    @Test
    fun importTakesThe8BitFileAndNoProjector() {
        assertEquals("gemma-Q8_0.gguf", picked("gemma-F16.gguf", "gemma-IQ4_XS.gguf", "gemma-Q4_K_M.gguf", "gemma-Q8_0.gguf", "mmproj-gemma-Q8_0.gguf", "imatrix.gguf"))
        assertEquals("m.q5_k_m.gguf", picked("m.q2_k.gguf", "m.q4_k_m.gguf", "m.q5_k_m.gguf", "m.fp16.gguf"))
        assertEquals("a-IQ2_M.gguf", picked("a-IQ2_M.gguf"), "one of a kind not ranked is still taken")
        assertEquals("a-F16.gguf", picked("a-F16.gguf", "a-UD-Q2_K_XL.gguf"))
        assertNull(picked("mmproj-model-f16.gguf", "imatrix_unsloth.gguf_file"))
        assertEquals("onnx/model.onnx", picked("a-Q8_0.gguf", "onnx/model.onnx"), "what initModel runs as it is comes first")
        assertEquals("ollama/a-f16.gguf", picked("model.safetensors", "ollama/a-f16.gguf", "pytorch_model.bin"), "weights nothing runs don't come before it")
    }

    @Test
    fun aGgufIsFoundByItsPathAndByItsFolder() {
        val one = file("one/Tiny-Q8_0.gguf")
        assertEquals(Gguf("Tiny-Q8_0", one.absoluteFile), GgufPrograms.find(one.path))
        assertEquals(Gguf("one", one.absoluteFile), GgufPrograms.find(one.parent))
        file("both/a.gguf"); file("both/model.onnx")
        assertNull(GgufPrograms.find(File(tmp, "both").path), "a folder with an ONNX is an ONNX model")
        val beside = file("weights/m.gguf"); file("weights/model.safetensors")
        assertEquals(beside.absoluteFile, GgufPrograms.find(beside.parent)?.file)
        assertNull(GgufPrograms.find("no-such-model"))
    }

    @Test
    fun anImportedGgufIsStillOneOnceItsProgramIsBesideIt() {
        val amp = ModelFolders.amp
        val gguf = File(amp.typeDir(ModelFolders.ModelType.GGUF, "gguf-test")!!.also { it.mkdirs() }, "m.gguf").also { it.writeBytes(ByteArray(16)) }
        val pte = File(amp.typeDir(ModelFolders.ModelType.PTD_PTE, "gguf-test")!!.also { it.mkdirs() }, "gguf-test.pte").also { it.writeBytes(ByteArray(16)) }
        try {
            assertEquals(Gguf("gguf-test", gguf.absoluteFile), GgufPrograms.find("gguf-test"))
        } finally {
            gguf.parentFile.deleteRecursively(); pte.parentFile.deleteRecursively()
        }
    }

    @Test
    fun whatAGgufCannotBeIsRefusedBeforeAnythingConverts() {
        val gguf = file("refused/m.gguf")
        assertTrue("takes no inputShape, backend or dtype" in assertFailsWith<IllegalArgumentException> { ModelConversions.convert(gguf.path, vektor.convert.AOTI, options = OptimOptions(backend = PteBackend.PORTABLE)) }.message!!)
        assertTrue("no GGUF at" in assertFailsWith<IllegalArgumentException> { InitModelOptimized.open(File(tmp, "gone.gguf").path) }.message!!)
        assertTrue("takes no inputShape" in assertFailsWith<IllegalArgumentException> { InitModelOptimized.open(gguf.path, OptimOptions(backend = PteBackend.PORTABLE)) }.message!!)
    }

    /** What a GGUF becomes for CoreML and AOTInductor: a decoder of a fixed length that keeps nothing between runs */
    @Test
    fun aDecoderOfAFixedLengthIsFilledUp() {
        val seen = ArrayList<Map<String, List<Long>>>()
        class Fixed(val rows: Int) : InteractionModel {
            override val inputs = listOf("input_ids", "position_ids").map { TensorSpec(it, listOf(1L, 4L), "int64") }
            override val outputs = listOf(TensorSpec("logits", null, "float32"))
            override fun inference(text: String) = emptyList<String>()
            override fun getStatus(): Any = "open"
            override fun close() = Unit
            override fun run(feeds: Map<String, Any>): Map<String, OnnxTensor> {
                seen += feeds.mapValues { (_, t) -> (t as OnnxTensor).longs().toList() }
                return mapOf("logits" to tensorOf(FloatArray(rows * 2) { it.toFloat() }, 1, rows.toLong(), 2))
            }
        }
        val last = TensorDecoder("m", Fixed(rows = 1))
        assertEquals(4, last.capacity)
        assertContentEquals(floatArrayOf(0f, 1f), last.step(longArrayOf(7, 8), 0))
        assertContentEquals(floatArrayOf(0f, 1f), last.step(longArrayOf(9), 2))
        assertEquals(listOf(listOf(7L, 8, 0, 0) to listOf(0L, 1, 0, 0), listOf(7L, 8, 9, 0) to listOf(0L, 1, 2, 0)), seen.map { it.getValue("input_ids") to it.getValue("position_ids") })
        assertContentEquals(floatArrayOf(2f, 3f), TensorDecoder("m", Fixed(rows = 4)).step(longArrayOf(7, 8), 0), "the row of the text's last token")
        assertTrue("4 tokens at most" in assertFailsWith<IllegalArgumentException> { last.step(longArrayOf(1, 2), 3) }.message!!)
    }

    @Test
    fun aProgramThatFailsIn4BitsIsMadeIn8() {
        fun check(passed: Boolean) = Verification(passed, "far".takeIf { !passed }, emptyList(), null)
        assertEquals("8da8w", GgufPrograms.instead("8da4w", 1_711_376_384, check(false)))
        assertNull(GgufPrograms.instead("8da4w", 1_711_376_384, check(true)))
        assertNull(GgufPrograms.instead("8da8w", 270_000_000, check(false)), "it is in 8 bits already")
        assertNull(GgufPrograms.instead("8da4w", 8_030_000_000, check(false)), "8 GB of weights")
    }

    /** The whole way, with a GGUF of one's own (VEKTOR_TEST_GGUF) and llm2pte installed: a few minutes */
    @Test
    fun aGgufConvertsAndAnswersOptIn() {
        val path = System.getenv("VEKTOR_TEST_GGUF")?.takeIf { File(it).isFile }
        assumeTrue("VEKTOR_TEST_GGUF names no .gguf; set it to run this", path != null)
        val gguf = assertNotNull(GgufPrograms.find(path!!))
        val opened = InitModelOptimized.open(path) as Optimized.TextOnExecuTorch
        opened.session.use { model ->
            assertTrue(model.inference("""{"messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":24}""").single().isNotBlank())
        }
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, gguf.name)
        assertNotNull(TextSetup.hub(listOf(dir)))
        assertEquals("checked", "checked".takeIf { ConvertedHome.read(File(dir, "${gguf.name}.pte")) != null })
    }
}
