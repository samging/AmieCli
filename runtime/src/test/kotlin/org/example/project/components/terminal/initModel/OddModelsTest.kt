package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import ai.onnxruntime.OnnxJavaType
import vektor.floats
import vektor.tensorOf
import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfListing
import org.example.project.components.terminal.window.controller.modelLoaders.imported.TextReader
import ai.onnxruntime.OnnxTensor
import java.awt.image.BufferedImage
import java.nio.file.Files
import java.util.Base64
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** What models of the Hub have that few others do, each found by running it */
class OddModelsTest {
    private fun taken(vararg paths: String) = HfListing.fromRepoFiles(paths.map { HfFile(it, 10) }).candidates.associate { c -> c.main.path to (c.files - c.main).map { it.path } }

    @Test
    fun weightsNamedForNoModelComeWithEachBesideThem() {
        assertEquals(mapOf("onnx/model.onnx" to listOf("onnx/weights.data"), "onnx/model_fa.onnx" to listOf("onnx/weights.data")),
            taken("onnx/model.onnx", "onnx/model_fa.onnx", "onnx/weights.data", "other/weights.data"))
        // Named for one, they are that one's
        assertEquals(mapOf("model.onnx" to listOf("model.data"), "model_q8.onnx" to listOf("model_q8.data")), taken("model.onnx", "model.data", "model_q8.onnx", "model_q8.data"))
        assertEquals(mapOf("model.onnx" to listOf("model.onnx_data", "model.onnx_data_1"), "model_fp16.onnx" to listOf("model_fp16.onnx.data")),
            taken("model.onnx", "model.onnx_data", "model.onnx_data_1", "model_fp16.onnx", "model_fp16.onnx.data"))
    }

    /** One ArgMax node: float [n, 3] -> int64 [n], as a classifier that names the class and gives no scores */
    @Test
    fun aClassNamedByItsNumberIsItsLabel() {
        val argMax = Base64.getDecoder().decode("CAg6ZAozCgF4EgVsYWJlbBoBYSIGQXJnTWF4KgsKBGF4aXMYAaABAioPCghrZWVwZGltcxgAoAECEgFnWhQKAXgSDwoNCAESCQoDEgFuCgIIA2IUCgVsYWJlbBILCgkIBxIFCgMSAW5CBAoAEA0=")
        ModelFixtures.importedFolder("odd-argmax", mapOf("model.onnx" to argMax))
        ModelFixtures.script().initModel("odd-argmax").use { assertEquals("off", it.answer("0.1 0.8 0.3")) }
        ModelFixtures.importedFolder("odd-argmax-bare", mapOf("model.onnx" to argMax), labels = null)
        ModelFixtures.script().initModel("odd-argmax-bare").use { assertEquals("2", it.answer("0.1 0.8 0.9")) }
    }

    /** Cast and an average: uint8 [1, 3, 7, 9] -> float [1, 3], as a mobile export that takes a photo's bytes and scales them itself */
    @Test
    fun aModelOfAPhotosBytesOpensAndGetsThem() {
        ModelFixtures.importedFolder("odd-bytes", mapOf("model.onnx" to Base64.getDecoder().decode("CAg6iAEKGQoDcmdiEgFmIgRDYXN0KgkKAnRvGAGgAQIKGQoBZhIBcCIRR2xvYmFsQXZlcmFnZVBvb2wKEgoBcBIEbWVhbiIHRmxhdHRlbhIFYnl0ZXNaHQoDcmdiEhYKFAgCEhAKAggBCgIIAwoCCAcKAggJYhYKBG1lYW4SDgoMCAESCAoCCAEKAggDQgQKABAN")), labels = null)
        val photo = Files.createTempFile("odd", ".png").toFile().also { it.deleteOnExit() }
        val red = BufferedImage(9, 7, BufferedImage.TYPE_INT_RGB).also { for (y in 0 until 7) for (x in 0 until 9) it.setRGB(x, y, 0xfa0a00) }
        ImageIO.write(red, "png", photo)
        ModelFixtures.script().initModel("odd-bytes").use { m ->
            assertTrue(m.inference(photo.path).first().startsWith("0:1"), "red is the most")
            fun row(of: OnnxTensor) = m.run(mapOf("rgb" to of)).values.single().floats().toList()
            assertEquals(listOf(200f, 200f, 200f), row(tensorOf(LongArray(189) { 200 }, 1, 3, 7, 9)))
            assertEquals(listOf(200f, 200f, 200f), row(OrtFeeds.tensor(ByteArray(189) { 200.toByte() }, longArrayOf(1, 3, 7, 9), OnnxJavaType.UINT8)))
            assertFailsWith<IllegalArgumentException> { row(tensorOf(LongArray(189) { 256 }, 1, 3, 7, 9)) }
        }
        assertEquals(200f, OrtFeeds.tensor(byteArrayOf(200.toByte()), longArrayOf(1), OnnxJavaType.UINT8).floats().single())
    }

    @Test
    fun oneTextIsNotPaddedWhateverItsTokenizerSays() {
        val dir = Files.createTempDirectory("odd-padding").toFile().also { it.deleteOnExit() }
        java.io.File(dir, "tokenizer.json").writeText("""{"version":"1.0","truncation":null,"padding":{"strategy":"BatchLongest","direction":"Right","pad_to_multiple_of":8,"pad_id":0,"pad_type_id":0,"pad_token":"[PAD]"},
            "added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[PAD]":0,"[UNK]":1,"hello":2,"there":3},"unk_token":"[UNK]"}}""")
        TextReader("odd", listOf(dir)).use { assertEquals(listOf(2L, 3L), it.read("hello there").ids.toList()) }
    }
}
