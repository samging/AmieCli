package org.example.project.components.terminal.window.controller.runtime

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Photo
import java.io.File
import java.util.Base64
import kotlin.math.ceil
import kotlin.math.max

/** A [Decoder] that also reads pictures: [look] turns one tile into tokens, [show] gives those the next text's picture tokens stand for */
internal interface PictureReader : Decoder {
    val rules: PictureRules

    /** What the model sees in [tile] (3 x side x side numbers): a row of numbers for each of its tokens, one after the other */
    fun look(tile: FloatArray): FloatArray

    /** What the picture tokens of the text read next stand for, in their order; forgotten with [reset] */
    fun show(seen: List<FloatArray>)
}

/**
 * How a model of the Idefics3 design (Granite Docling, SmolVLM) is given a picture, from the pictures.json beside its program: made as
 * large as [longest] and cut in tiles of [side] by [side], then the whole of it once more in one tile, as transformers'
 * Idefics3ImageProcessor does. Each tile is [tokens] times the token [image] in the prompt.
 */
internal class PictureRules(val side: Int, val longest: Int, val tokens: Int, val image: Long, private val mean: List<Double>, private val std: List<Double>) {
    class Tiles(val rows: Int, val columns: Int, val pixels: List<FloatArray>)

    fun tiles(photo: Photo): Tiles {
        val filter = Photo.Filter.LANCZOS
        val (h, w) = scaled(photo.height, photo.width, longest).let { (h, w) -> h + h % 2 to w + w % 2 }
        val sized = photo.resized(max(h, 1), max(w, 1), filter)
        val (tall, wide) = whole(sized.height, sized.width)
        val full = sized.resized(tall, wide, filter)
        val rows = tall / side
        val columns = wide / side
        if (rows == 1 && columns == 1) return Tiles(0, 0, listOf(numbers(full)))
        val parts = (0 until rows).flatMap { r -> (0 until columns).map { c -> numbers(full.part(r * side, c * side, side, side)) } }
        return Tiles(rows, columns, parts + numbers(full.resized(side, side, filter)))
    }

    /** What stands for a picture cut in [tiles] in the prompt */
    fun text(tiles: Tiles): String = buildString {
        val one = IMAGE.repeat(tokens)
        for (r in 1..tiles.rows) {
            for (c in 1..tiles.columns) append(AROUND).append("<row_${r}_col_$c>").append(one)
            append('\n')
        }
        if (tiles.rows > 0) append('\n')
        append(AROUND).append("<global-img>").append(one).append(AROUND)
    }

    /** [height] by [width] with its longer side made [to], the other in proportion */
    private fun scaled(height: Int, width: Int, to: Int): Pair<Int, Int> {
        val ratio = width.toDouble() / height
        return if (width >= height) (to / ratio).toInt() to to else to to (to * ratio).toInt()
    }

    /** The sides as whole numbers of tiles */
    private fun whole(height: Int, width: Int): Pair<Int, Int> {
        fun up(v: Int) = ceil(v.toDouble() / side).toInt() * side
        val (h, w) = scaled(height, width, up(max(height, width)))
        return up(h) to up(w)
    }

    private fun numbers(tile: Photo): FloatArray = tile.tensor(3, 1) { v, c -> ((v / 255 - mean[c]) / std[c]).toFloat() }.data as FloatArray

    companion object {
        const val FILE = "pictures.json"
        const val IMAGE = "<image>"
        private const val AROUND = "<fake_token_around_image>"

        fun of(dir: File): PictureRules {
            val o = Json.parseToJsonElement(File(dir, FILE).readText()).jsonObject
            fun int(key: String) = o.getValue(key).jsonPrimitive.int
            fun three(key: String) = o.getValue(key).jsonArray.map { it.jsonPrimitive.double }
            return PictureRules(int("side"), int("longest"), int("tokens"), int("image").toLong(), three("mean"), three("std"))
        }
    }
}

/** What a chat's turn says: its text, with [PictureRules.IMAGE] where each of its [pictures] goes */
internal data class Turn(val role: String, val text: String, val pictures: List<Photo> = emptyList())

/** The pictures in what a model is asked */
internal object Asked {
    private val NAMED = Regex("""^\s*(?:"([^"\n]+)"|(\S+?\.(?:png|jpe?g|gif|bmp)))(?:\s*[:,]\s*|\s+)(\S.*)$""", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL))

    /** `page.png` or `page.png What is the total?`: the picture and what is asked, [usual] when it is nothing; null when it names no picture */
    fun aboutPicture(text: String, usual: String): Turn? {
        Photo.named(text)?.let { return picture(Photo.read(it), usual) }
        val m = NAMED.find(text) ?: return null
        val file = Photo.named(m.groupValues[1].ifEmpty { m.groupValues[2] }) ?: return null
        return picture(Photo.read(file), m.groupValues[3].trim())
    }

    private fun picture(photo: Photo, ask: String) = Turn("user", PictureRules.IMAGE + ask, listOf(photo))

    /**
     * A message of a chat completions request: its content a text, or parts of `{"type": "text", "text"}` and
     * `{"type": "image_url", "image_url": {"url"}}`, the url a file's path or a `data:` one. Nothing is fetched
     */
    fun turn(message: JsonObject): Turn {
        val role = message.getValue("role").jsonPrimitive.content
        val content = message.getValue("content")
        if (content !is JsonArray) return Turn(role, content.jsonPrimitive.content)
        val pictures = ArrayList<Photo>()
        val text = content.joinToString("") { part ->
            val o = part.jsonObject
            when (val type = o["type"]?.jsonPrimitive?.contentOrNull) {
                "text" -> o.getValue("text").jsonPrimitive.content
                "image", "image_url" -> PictureRules.IMAGE.also { pictures += read(url(o["image_url"] ?: o["image"] ?: o["url"])) }
                else -> throw IllegalArgumentException("a message's content has a part of type $type; text and image_url are read")
            }
        }
        return Turn(role, text, pictures)
    }

    private fun url(at: JsonElement?): String =
        ((at as? JsonObject)?.get("url") as? JsonPrimitive ?: at as? JsonPrimitive)?.contentOrNull ?: throw IllegalArgumentException("a message's image has no url")

    private fun read(url: String): Photo {
        if (url.startsWith("data:")) {
            val bytes = runCatching { Base64.getMimeDecoder().decode(url.substringAfter("base64,", "")) }.getOrNull()?.takeIf { it.isNotEmpty() }
                ?: throw IllegalArgumentException("a message's image is no base64 data: url")
            val file = File.createTempFile("picture", ".img")
            return try { file.writeBytes(bytes); Photo.read(file) } finally { file.delete() }
        }
        require(!url.startsWith("http://") && !url.startsWith("https://")) { "a message's image is a web address, and nothing is fetched for a model: give a file's path or a data: url" }
        return Photo.read(File(if (url.startsWith("file:")) java.net.URI(url).path else if (url.startsWith("~/")) System.getProperty("user.home") + url.drop(1) else url))
    }
}

/** A model that got stuck: it says the same again and again until its memory is full, as small ones do on a picture they can't make out */
internal object Repeats {
    /** Said so often in a row, at least [TOKENS] tokens in all, no page means it: table rows alike are fewer */
    private const val TIMES = 6
    private const val TOKENS = 60
    private const val LONGEST = 200

    /** How many tokens of [made] to keep when its end repeats itself, the repeated part once; null when it doesn't */
    fun keep(made: List<Long>): Int? = (1..minOf(LONGEST, made.size / TIMES)).firstOrNull { length ->
        val span = maxOf(length * TIMES, TOKENS)
        made.size >= span + length && (made.size - span until made.size).all { made[it] == made[it - length] } &&
            // Empty cells and dotted lines are a page's own
            made.subList(made.size - length, made.size).distinct().size >= 4
    }?.let { length ->
        var from = made.size - length
        while (from > 0 && made[from - 1] == made[from - 1 + length]) from--
        from + length
    }
}

/** What Granite Docling writes, DocTags (`<text><loc_1>…Invoice</text>`), as plain text: a line for each part, a table's cells between bars */
internal object DocTags {
    /** The token that says a model writes them */
    const val MARK = "<doctag>"

    private val CELL = Regex("""<(?:fcel|ched|rhed|srow)>""")
    private val EMPTY_CELL = Regex("""<(?:ecel|lcel|ucel|xcel)>""")
    // Only the tags it has: what the page itself says in angle brackets stays
    private val TAG = Regex("""</?(?:doctag|loc_\d+|text|title|section_header_level_\d+|page_header|page_footer|footnote|caption|list_item|ordered_list|unordered_list|picture|chart|otsl|formula|code|checkbox_selected|checkbox_unselected|paragraph|group|page_break|_[A-Za-z+#]+_)>""")
    private val BREAK = Regex("""</(?:text|title|section_header_level_\d+|page_header|page_footer|footnote|caption|list_item|formula|code|paragraph|otsl)>|<nl>""")

    /**
     * Watches a table being written: one it saw and gave a place always has a cell, but whether to write them or to end the table there is
     * a close call for the model, which rounding its numbers to 8 bits tips (4 tables of 8 came out empty). [id] is a tag's token
     */
    class Tables(id: (String) -> Long?) {
        private val opens = id("<otsl>")
        private val ends = id("</otsl>")
        private val cells = listOf("<fcel>", "<ched>", "<rhed>", "<srow>", "<ecel>", "<lcel>", "<ucel>", "<xcel>").mapNotNull(id).toSet()
        private var empty = false

        /** The token that may not come next: a table's end before its first cell */
        val not: Int? get() = ends?.toInt()?.takeIf { empty && cells.isNotEmpty() }

        fun wrote(token: Long) { if (token == opens) empty = true else if (token in cells || token == ends) empty = false }
    }

    fun plain(tags: String): String = tags
        .replace(BREAK, "\n")
        .replace(CELL, " | ").replace(EMPTY_CELL, " | ")
        .replace("<checkbox_selected>", "[x] ").replace("<checkbox_unselected>", "[ ] ")
        .replace(TAG, "")
        .lines().map { it.trim().removePrefix("| ").trim() }.filter { it.isNotEmpty() && it.any { c -> c != '|' && c != ' ' } }
        .joinToString("\n")
}
