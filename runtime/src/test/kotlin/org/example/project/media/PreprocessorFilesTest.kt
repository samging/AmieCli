package org.example.project.media

import vektor.floats
import vektor.shape
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.example.project.components.terminal.window.controller.modelLoaders.imported.*
import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.io.File
import java.nio.file.Files
import javax.imageio.ImageIO
import javax.sound.sampled.*
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.*

/** Sound and image files turned into the tensors a model takes, as its preprocessor_config.json says */
class PreprocessorFilesTest {
    private val dir = Files.createTempDirectory("media").toFile()
    @AfterTest fun clean() { dir.deleteRecursively() }

    private fun of(config: String) = Preprocessor(Json.parseToJsonElement(config).jsonObject)

    private fun wav(name: String, rate: Int, channels: Int, frames: Int, value: (Int, Int) -> Double): File {
        val bytes = ByteArray(frames * channels * 2)
        for (i in 0 until frames) for (c in 0 until channels) {
            val v = (value(i, c) * 32767).toInt()
            bytes[(i * channels + c) * 2] = v.toByte()
            bytes[(i * channels + c) * 2 + 1] = (v shr 8).toByte()
        }
        val format = AudioFormat(rate.toFloat(), 16, channels, true, false)
        return File(dir, name).also { AudioSystem.write(AudioInputStream(ByteArrayInputStream(bytes), format, frames.toLong()), AudioFileFormat.Type.WAVE, it) }
    }

    private fun picture(width: Int, height: Int, rgb: (Int, Int) -> Int = { _, _ -> 0xFF8000 }): File {
        val image = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
        for (x in 0 until width) for (y in 0 until height) image.setRGB(x, y, rgb(x, y))
        return File(dir, "$width-$height.png").also { ImageIO.write(image, "png", it) }
    }

    @Test
    fun `the config says whether it is sound or an image, and one that says neither is refused`() {
        assertEquals(Preprocessor.Kind.AUDIO, of("""{"feature_extractor_type":"WhisperFeatureExtractor"}""").kind)
        assertEquals("input_features", of("""{"feature_size":80}""").inputName)
        assertEquals("pixel_values", of("""{"image_processor_type":"ViT"}""").inputName)
        assertFailsWith<IllegalArgumentException> { of("{}") }
        File(dir, "preprocessor_config.json").writeText("""{"feature_size":20,"n_fft":200}""")
        assertEquals(20, Preprocessor.of(listOf(File(dir, "none"), dir))!!.melBins)
        File(dir, "preprocessor_config.json").writeText("[1")
        assertNull(Preprocessor.of(listOf(dir)))
        assertNull(Preprocessor.of(emptyList()))
    }

    @Test
    fun `two channels become one and another rate is brought to the asked one`() {
        val sound = wav("s.wav", 8000, 2, 800) { _, c -> if (c == 0) 0.5 else 0.0 }
        val same = Audio.read(sound, 8000)
        assertEquals(800, same.size)
        assertTrue(same.all { abs(it - 0.25f) < 0.001f })
        val twice = Audio.read(sound, 16000)
        assertEquals(1600, twice.size)
        assertTrue(twice.all { abs(it - 0.25f) < 0.001f })
        assertEquals(listOf(0f, 0.5f, 1f, 1f), Audio.resample(floatArrayOf(0f, 1f), 1, 2).toList())
        assertEquals(0, Audio.resample(FloatArray(0), 8000, 16000).size)
    }

    @Test
    fun `a file that is no sound, or not there, is refused with what to do`() {
        val text = File(dir, "a.mp3").apply { writeText("not sound") }
        assertTrue("afconvert" in assertFailsWith<IllegalArgumentException> { Audio.read(text, 16000) }.message!!)
        assertTrue("no such file" in assertFailsWith<IllegalArgumentException> { of("""{"feature_size":80}""").tensor(File(dir, "gone.wav")) }.message!!)
    }

    @Test
    fun `a tone is loudest in the mel bin of its pitch, padded to the chunk`() {
        val config = """{"feature_size":20,"sampling_rate":8000,"chunk_length":1,"n_fft":200,"hop_length":80}"""
        fun loudest(hz: Double): Int {
            val t = of(config).tensor(wav("t$hz.wav", 8000, 1, 4000) { i, _ -> 0.5 * sin(2 * PI * hz * i / 8000) })
            assertEquals(listOf(1L, 20L, 100L), t.shape)
            val values = t.floats()
            assertTrue(values.all { it.isFinite() })
            // The second half is the padding, the quietest there is
            assertTrue((0 until 20).all { values[it * 100 + 90] <= values[it * 100 + 20] })
            return (0 until 20).maxBy { values[it * 100 + 20] }
        }
        assertTrue(loudest(300.0) < loudest(1000.0))
        assertTrue(loudest(1000.0) < loudest(3000.0))
    }

    @Test
    fun `an image is sized, scaled and normalized as the config says`() {
        val red = picture(10, 6) { _, _ -> 0xFF0000 }
        val t = of("""{"size":{"height":4,"width":8},"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]}""").tensor(red)
        assertEquals(listOf(1L, 3L, 4L, 8L), t.shape)
        assertEquals(1f, t.floats().first(), 0.01f)
        assertEquals(-1f, t.floats().last(), 0.01f)
        val raw = of("""{"size":4,"do_rescale":false}""").tensor(red)
        assertEquals(255f, raw.floats().first(), 0.5f)
        val turned = of("""{"size":[4,4],"do_flip_channel_order":true}""").tensor(red)
        assertEquals(0f, turned.floats().first(), 0.01f)
        assertEquals(1f, turned.floats().last(), 0.01f)
    }

    @Test
    fun `a crop keeps the middle`() {
        // White in the middle, black at the edges
        val file = picture(100, 100) { x, y -> if (x in 25..74 && y in 25..74) 0xFFFFFF else 0 }
        val middle = of("""{"size":{"shortest_edge":40},"crop_size":{"height":10,"width":10},"do_center_crop":true}""").tensor(file)
        assertEquals(listOf(1L, 3L, 10L, 10L), middle.shape)
        assertTrue(middle.floats().all { it > 0.9f })
        val pct = of("""{"size":{"shortest_edge":20},"crop_pct":0.5}""").tensor(file)
        assertEquals(listOf(1L, 3L, 20L, 20L), pct.shape)
        assertTrue(pct.floats().average() > 0.9)
        assertEquals(listOf(1L, 3L, 224L, 224L), of("""{"image_processor_type":"x"}""").tensor(file).shape)
    }

    @Test
    fun `the model's own shape goes before the config's, with the channels last or one`() {
        val file = picture(12, 12)
        val p = of("""{"size":30,"image_mean":[0.2,0.4,0.6],"image_std":[1,1,1]}""")
        assertEquals(listOf(1L, 6L, 7L, 3L), p.image(file, listOf(1, 6, 7, 3), axis = 3).shape)
        assertEquals(listOf(1L, 1L, 5L, 5L), p.image(file, listOf(1, 1, 5, 5)).shape)
    }
}
