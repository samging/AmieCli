package org.example.project.components.terminal.initMod

import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Photo
import org.example.project.components.terminal.window.controller.modelLoaders.imported.PhotoInput

/** A photo becomes the input its model declares, resized to the values Pillow gives. */
class PhotoInputTest {
    private val dir: File = kotlin.io.path.createTempDirectory("photo").toFile()

    @AfterTest
    fun clean() { dir.deleteRecursively() }

    private fun image() = BufferedImage(9, 7, BufferedImage.TYPE_INT_RGB).also { im ->
        for (y in 0 until 7) for (x in 0 until 9) im.setRGB(x, y, ((x * 37 + y * 11) % 256 shl 16) or ((x * x * 9 + y * 50) % 256 shl 8) or (x * y * 23) % 256)
    }

    private val file by lazy { File(dir, "a photo.png").also { ImageIO.write(image(), "png", it) } }

    private fun channel(t: Tensor, c: Int): List<Int> = (t.data as FloatArray).let { v -> val n = v.size / t.shape[1].toInt(); v.slice(c * n until (c + 1) * n).map { it.toInt() } }

    private fun values(p: Photo) = p.tensor(3, 1) { v, _ -> v.toFloat() }

    @Test
    fun resizesAsPillowDoes() {
        // Image.resize((4, 3), filter), its red values, and (12, 10): the sum of all and the pixel at row 5, column 7
        val smaller = mapOf(
            Photo.Filter.BILINEAR to listOf(40, 115, 181, 70, 64, 139, 185, 79, 88, 163, 160, 66),
            Photo.Filter.BICUBIC to listOf(33, 114, 196, 64, 58, 141, 195, 72, 83, 172, 160, 60),
            Photo.Filter.LANCZOS to listOf(30, 112, 202, 64, 55, 144, 197, 70, 78, 182, 157, 53),
            Photo.Filter.NEAREST to listOf(48, 122, 196, 14, 70, 144, 218, 36, 92, 166, 240, 58),
        )
        val larger = mapOf(
            Photo.Filter.BILINEAR to (38255 to listOf(216, 137, 128)),
            Photo.Filter.BICUBIC to (38348 to listOf(221, 143, 125)),
            Photo.Filter.LANCZOS to (38436 to listOf(223, 146, 126)),
            Photo.Filter.NEAREST to (39028 to listOf(218, 119, 89)),
        )
        val photo = Photo.read(file)
        for (filter in Photo.Filter.entries) {
            assertEquals(smaller[filter], channel(values(photo.resized(3, 4, filter)), 0), "$filter")
            val t = values(photo.resized(10, 12, filter))
            val sum = (t.data as FloatArray).sum().toInt()
            assertTrue(kotlin.math.abs(sum - larger.getValue(filter).first) <= 20, "$filter $sum")
            assertEquals(larger.getValue(filter).second, (0 until 3).map { channel(t, it)[5 * 12 + 7] }, "$filter")
        }
    }

    @Test
    fun aGrayscaleModelGetsBrightness() {
        val t = Photo.read(file).tensor(1, 1) { v, _ -> v.toFloat() }
        assertEquals(listOf(65, 87, 119, 162, 215, 129, 174, 32, 128), channel(t, 0).subList(18, 27))
        // A gray file keeps its values: getRGB would brighten them
        val gray = BufferedImage(2, 1, BufferedImage.TYPE_BYTE_GRAY).also { it.raster.setSample(0, 0, 0, 100); it.raster.setSample(1, 0, 0, 7) }
        assertContentEquals(floatArrayOf(100f, 7f), Photo.of(gray).tensor(1, 1) { v, _ -> v.toFloat() }.data as FloatArray)
    }

    @Test
    fun anInputIsMadeInTheShapeItsModelDeclares() {
        fun shape(vararg n: Long) = PhotoInput.feeds("m", file, listOf(TensorSpec("x", n.toList(), "float32")), null, listOf(dir)).getValue("x") as Tensor
        assertEquals(listOf(1L, 3L, 32L, 48L), shape(1, 3, 32, 48).shape)
        assertEquals(listOf(1L, 1L, 28L, 28L), shape(-1, 1, 28, 28).shape)
        assertEquals(listOf(1L, 20L, 24L, 3L), shape(1, 20, 24, 3).shape)
        // 0 to 1 without a config, normalized and cropped with one
        assertTrue((shape(1, 3, 32, 48).data as FloatArray).all { it in 0f..1f })
        File(dir, "preprocessor_config.json").writeText("""{"do_center_crop": true, "crop_size": 4, "size": {"shortest_edge": 7}, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "resample": 2}""")
        val cropped = shape(1, 3, 4, 4)
        // The photo is 7 by 9 already: its middle, from row 1 and column 2
        assertEquals(listOf(85, 122, 159, 196), (cropped.data as FloatArray).take(4).map { Math.round((it * 0.5f + 0.5f) * 255) })
    }

    @Test
    fun aModelOfBlueGreenRedGetsThemAsTheyAre() {
        // MobileViT's config: the channels turned, and nothing normalized as no mean is given
        File(dir, "preprocessor_config.json").writeText("""{"do_flip_channel_order": true, "do_rescale": true, "size": {"height": 7, "width": 9}}""")
        val t = PhotoInput.feeds("m", file, listOf(TensorSpec("x", listOf(1, 3, 7, 9), "float32")), null, listOf(dir)).getValue("x") as Tensor
        val rgb = Photo.read(file).tensor(3, 1) { v, _ -> (v / 255).toFloat() }.data as FloatArray
        assertContentEquals(rgb.copyOfRange(126, 189) + rgb.copyOfRange(63, 126) + rgb.copyOfRange(0, 63), t.data as FloatArray)
    }

    @Test
    fun aDetectorsOtherInputsAreFilled() {
        val feeds = PhotoInput.feeds("m", file, listOf(TensorSpec("images", listOf(-1, 3, 16, 16), "float32"), TensorSpec("orig_target_sizes", listOf(-1, 2), "int64")), null, listOf(dir))
        assertContentEquals(longArrayOf(7, 9), (feeds.getValue("orig_target_sizes") as Tensor).data as LongArray)
        val mask = PhotoInput.feeds("m", file, listOf(TensorSpec("pixel_values", listOf(-1, 3, 16, 16), "float32"), TensorSpec("pixel_mask", listOf(-1, 64, 64), "int64")), null, listOf(dir)).getValue("pixel_mask") as Tensor
        assertEquals(listOf(1L, 64L, 64L), mask.shape)
    }

    @Test
    fun onlyAnImageFileIsAPhoto() {
        val image = listOf(TensorSpec("x", listOf(1, 3, 8, 8), "float32"))
        assertEquals(file, PhotoInput.named(" \"${file.path}\" ", image))
        assertNull(PhotoInput.named("1.5, 2.25", image))
        assertNull(PhotoInput.named(file.path, listOf(TensorSpec("x", listOf(1, 4), "float32"))))
        assertFailsWith<IllegalArgumentException> { PhotoInput.named("nowhere.jpg", image) }
    }

    @Test
    fun aTextFillsAFixedLength() {
        val text = org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
        val ids = longArrayOf(49406, 5, 6, 49407)
        assertContentEquals(longArrayOf(49406, 5, 6, 49407, 0, 0), text.fitted(ids, 6))
        assertContentEquals(longArrayOf(49406, 5, 49407), text.fitted(ids, 3))
        assertContentEquals(ids, text.fitted(ids, -1))
    }

    @Test
    fun aClassifierAnswersItsLabels() {
        val scores = mapOf("logits" to Tensor.of(floatArrayOf(0f, 3f), 1, 2))
        assertTrue(PhotoInput.answer(scores, mapOf(0 to "cat", 1 to "dog")).first().startsWith("dog:0.95"))
        // TensorFlow's list of labels, given to a model without its background
        assertTrue(PhotoInput.answer(scores, mapOf(0 to "background", 1 to "cat", 2 to "dog")).first().startsWith("dog:0.95"))
        // A list that is another model's names nothing
        assertTrue(PhotoInput.answer(scores, (0 until 9).associateWith { "x$it" }).first().startsWith("1:0.95"))
        assertEquals(listOf("masks float32 [1, 1, 2, 1]"), PhotoInput.answer(mapOf("masks" to Tensor.of(floatArrayOf(0f, 3f), 1, 1, 2, 1)), emptyMap()))
    }
}
