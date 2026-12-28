package org.example.project.components.terminal.window.controller.modelLoaders.imported

import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import org.example.project.components.terminal.integrations.amiePilot.Tensor

/** A photo's red, green and blue, 0 to 255, row by row, resized as Pillow resizes: the models learned from photos made that way */
internal class Photo(val height: Int, val width: Int, private val rgb: FloatArray) {
    /** What a resized pixel is made of: how far around it is looked, and what each distance weighs */
    enum class Filter(val reach: Double, val weight: (Double) -> Double) {
        NEAREST(0.0, { 1.0 }),
        BILINEAR(1.0, { x -> max(0.0, 1 - abs(x)) }),
        BICUBIC(2.0, { v ->
            val x = abs(v)
            if (x < 1) (1.5 * x - 2.5) * x * x + 1 else if (x < 2) -0.5 * (((x - 5) * x + 8) * x - 4) else 0.0
        }),
        LANCZOS(3.0, { x -> if (abs(x) >= 3) 0.0 else sinc(x) * sinc(x / 3) });

        companion object {
            /** By Pillow's number, which `resample` of a config is; bilinear for one that isn't here */
            fun of(number: Int): Filter = when (number) { 0 -> NEAREST; 1 -> LANCZOS; 3 -> BICUBIC; else -> BILINEAR }
        }
    }

    fun resized(toHeight: Int, toWidth: Int, filter: Filter): Photo {
        if (toHeight == height && toWidth == width) return this
        // Across, then down, each rounded to a whole value as an 8-bit image is
        val across = weights(width, toWidth, filter)
        val mid = FloatArray(height * toWidth * 3)
        for (y in 0 until height) for (x in 0 until toWidth) {
            val (from, w) = across[x]
            for (c in 0 until 3) {
                var sum = 0.0
                for (k in w.indices) sum += w[k] * rgb[(y * width + from + k) * 3 + c]
                mid[(y * toWidth + x) * 3 + c] = whole(sum)
            }
        }
        val down = weights(height, toHeight, filter)
        val out = FloatArray(toHeight * toWidth * 3)
        for (y in 0 until toHeight) {
            val (from, w) = down[y]
            for (i in 0 until toWidth * 3) {
                var sum = 0.0
                for (k in w.indices) sum += w[k] * mid[(from + k) * toWidth * 3 + i]
                out[y * toWidth * 3 + i] = whole(sum)
            }
        }
        return Photo(toHeight, toWidth, out)
    }

    /** Its middle, [toHeight] by [toWidth] */
    fun cropped(toHeight: Int, toWidth: Int): Photo = part((height - toHeight) / 2, (width - toWidth) / 2, toHeight, toWidth)

    /** The [toHeight] by [toWidth] of it that begin at [top] and [left] */
    fun part(top: Int, left: Int, toHeight: Int, toWidth: Int): Photo {
        val out = FloatArray(toHeight * toWidth * 3)
        for (y in 0 until toHeight) rgb.copyInto(out, y * toWidth * 3, ((top + y) * width + left) * 3, ((top + y) * width + left + toWidth) * 3)
        return Photo(toHeight, toWidth, out)
    }

    /** Gray, and from black to white: a page photographed in the shade or in yellow light as a scan of it is. The darkest and brightest 2 in 100 don't count */
    fun evened(): Photo {
        val gray = IntArray(height * width) { whole(0.299 * rgb[it * 3] + 0.587 * rgb[it * 3 + 1] + 0.114 * rgb[it * 3 + 2]).toInt() }
        val counts = IntArray(256).also { gray.forEach { v -> it[v]++ } }
        fun edge(values: IntProgression): Int { var left = gray.size / 50; return values.firstOrNull { left -= counts[it]; left < 0 } ?: values.first }
        val dark = edge(0..255)
        val bright = edge(255 downTo 0)
        if (bright <= dark) return this
        return Photo(height, width, FloatArray(rgb.size) { whole((gray[it / 3] - dark) * 255.0 / (bright - dark)) })
    }

    /** Its red and blue in each other's place */
    fun turned(): Photo = Photo(height, width, FloatArray(rgb.size) { rgb[when (it % 3) { 0 -> it + 2; 2 -> it - 2; else -> it }] })

    /** One image of [channels] (1 its brightness, 3, or 4 with an opaque alpha) on [axis], each value made by [value] from 0 to 255 and its channel */
    fun tensor(channels: Int, axis: Int, value: (Double, Int) -> Float): Tensor {
        require(channels == 1 || channels == 3 || channels == 4) { "a photo has 1, 3 or 4 channels, the model takes $channels" }
        val out = FloatArray(channels * height * width)
        for (i in 0 until height * width) for (c in 0 until channels) {
            val v = when {
                channels == 1 -> whole(0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2])
                c == 3 -> 255f
                else -> rgb[i * 3 + c]
            }
            out[if (axis == 1) c * height * width + i else i * channels + c] = value(v.toDouble(), c)
        }
        val h = height.toLong()
        val w = width.toLong()
        return if (axis == 1) Tensor.of(out, 1, channels.toLong(), h, w) else Tensor.of(out, 1, h, w, channels.toLong())
    }

    companion object {
        private val ENDINGS = setOf("jpg", "jpeg", "png", "gif", "bmp")

        /** The image file [text] names; null when it is a text or numbers. One that names a file that isn't there is refused */
        fun named(text: String): File? {
            val path = text.trim().removeSurrounding("\"")
            if (path.isEmpty() || '\n' in path || File(path).extension.lowercase() !in ENDINGS) return null
            val file = File(if (path.startsWith("~/")) System.getProperty("user.home") + path.drop(1) else path)
            require(file.isFile) { "no such file: ${file.path}" }
            return file
        }

        fun read(file: File): Photo {
            require(file.isFile) { "no such file: ${file.path}" }
            return of(decoded(file) ?: throw IllegalArgumentException("${file.name} is no image ImageIO reads (png, jpeg, gif, bmp)"))
        }

        /** [file] in the colors it is written in: ImageIO.read turns a JPEG with a color profile (Adobe RGB) into sRGB */
        private fun decoded(file: File): BufferedImage? = ImageIO.createImageInputStream(file)?.use { stream ->
            val reader = ImageIO.getImageReaders(stream).asSequence().firstOrNull() ?: return null
            try {
                reader.input = stream
                // A small file can claim to be a picture that fills the memory
                require(reader.getWidth(0).toLong() * reader.getHeight(0) <= 100_000_000) { "${file.name} is ${reader.getWidth(0)} by ${reader.getHeight(0)}, over 100 megapixels" }
                val own = reader.getImageTypes(0).asSequence().firstOrNull { it.numBands == 3 && !it.colorModel.colorSpace.isCS_sRGB && it.colorModel.colorSpace.type == java.awt.color.ColorSpace.TYPE_RGB }
                reader.read(0, reader.defaultReadParam.apply { if (own != null) destinationType = own })
            } finally {
                reader.dispose()
            }
        }

        fun of(image: BufferedImage): Photo {
            val out = FloatArray(image.height * image.width * 3)
            // The values the file holds, as Pillow gives them: getRGB would convert them by the photo's color profile,
            // and brighten a gray one. A palette or packed pixels have no such samples
            val plain = image.raster.numBands.let { n -> image.colorModel is java.awt.image.ComponentColorModel && image.raster.dataBuffer.dataType == java.awt.image.DataBuffer.TYPE_BYTE && n in 1..4 }
            val colors = image.raster.numBands >= 3
            for (y in 0 until image.height) for (x in 0 until image.width) {
                val at = (y * image.width + x) * 3
                if (plain) for (c in 0 until 3) out[at + c] = image.raster.getSample(x, y, if (colors) c else 0).toFloat() else {
                    val v = image.getRGB(x, y)
                    out[at] = ((v shr 16) and 0xff).toFloat()
                    out[at + 1] = ((v shr 8) and 0xff).toFloat()
                    out[at + 2] = (v and 0xff).toFloat()
                }
            }
            return Photo(image.height, image.width, out)
        }

        private fun whole(v: Double): Float = floor(v + 0.5).coerceIn(0.0, 255.0).toFloat()

        private fun sinc(x: Double): Double = if (x == 0.0) 1.0 else sin(PI * x) / (PI * x)

        /** For each of [to] places, the first of the [from] places it is made of and what each weighs */
        private fun weights(from: Int, to: Int, filter: Filter): List<Pair<Int, DoubleArray>> {
            val scale = from.toDouble() / to
            if (filter == Filter.NEAREST) return List(to) { min(from - 1, floor((it + 0.5) * scale).toInt()) to doubleArrayOf(1.0) }
            // Made smaller, each place looks at all it covers
            val wide = max(1.0, scale)
            return List(to) { i ->
                val center = (i + 0.5) * scale
                val first = max(0, floor(center - filter.reach * wide + 0.5).toInt())
                val last = min(from, floor(center + filter.reach * wide + 0.5).toInt())
                val w = DoubleArray(max(1, last - first)) { filter.weight((first + it + 0.5 - center) / wide) }
                val sum = w.sum()
                first to (if (sum == 0.0) w else DoubleArray(w.size) { w[it] / sum })
            }
        }
    }
}
