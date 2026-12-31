package org.example.project.components.terminal.conversion

import vektor.floats
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initModelOptimized.InitModelOptimized
import org.example.project.components.terminal.initModelOptimized.Optimized
import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfListing
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Photo
import org.example.project.components.terminal.window.controller.runtime.Asked
import org.example.project.components.terminal.window.controller.runtime.DocTags
import org.example.project.components.terminal.window.controller.runtime.PictureRules
import org.example.project.components.terminal.window.controller.runtime.Repeats
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import java.util.Base64
import java.util.zip.GZIPInputStream
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PictureTest {
    private val tmp = Files.createTempDirectory("pictures").toFile().also { it.deleteOnExit() }
    private val rules = PictureRules(side = 32, longest = 64, tokens = 4, image = 9, mean = List(3) { 0.5 }, std = List(3) { 0.5 })
    private fun resource(name: String) = javaClass.getResourceAsStream("/pictures/$name")!!.readBytes()
    private fun picture(name: String) = File(tmp, "$name.png").also { it.writeBytes(resource("$name.png")) }
    private fun file(path: String) = File(tmp, path).also { it.parentFile.mkdirs(); it.writeBytes(ByteArray(16)) }

    /** The .gz are what transformers' Idefics3ImageProcessor made of the .png, 0 to 255 */
    @Test
    fun aPictureIsCutAsTransformersCutsIt() {
        for ((name, rows, columns) in listOf(Triple("wide", 1, 2), Triple("tall", 2, 1), Triple("small", 2, 2))) {
            val want = GZIPInputStream(resource("$name.${rows}x$columns.gz").inputStream()).readBytes()
            val tiles = rules.tiles(Photo.read(picture(name)))
            assertEquals(rows to columns, tiles.rows to tiles.columns, name)
            assertEquals(rows * columns + 1, tiles.pixels.size)
            val got = tiles.pixels.flatMap { it.toList() }
            assertEquals(want.size, got.size)
            val off = got.indices.maxOf { abs((got[it] * 0.5 + 0.5) * 255 - (want[it].toInt() and 0xff)) }
            assertTrue(off <= 1.01, "$name: a value is $off off")
        }
    }

    @Test
    fun aPictureIsWrittenTileByTileThenWhole() {
        val a = "<fake_token_around_image>"; val i = "<image>".repeat(4)
        assertEquals("$a<row_1_col_1>$i$a<row_1_col_2>$i\n\n$a<global-img>$i$a", rules.text(PictureRules.Tiles(1, 2, emptyList())))
        assertEquals("$a<global-img>$i$a", rules.text(PictureRules.Tiles(0, 0, emptyList())))
    }

    @Test
    fun aPictureIsNamedAloneOrWithAQuestion() {
        val path = picture("wide").path
        assertEquals("<image>Read it", Asked.aboutPicture(path, "Read it")!!.text)
        assertEquals("<image>What is the total?", Asked.aboutPicture("$path What is the total?", "Read it")!!.text)
        assertEquals("<image>What is it?", Asked.aboutPicture("\"$path\": What is it?", "Read it")!!.text)
        assertNull(Asked.aboutPicture("What is a png?", "Read it"))
        assertTrue("no such file" in assertFailsWith<IllegalArgumentException> { Asked.aboutPicture("gone.png what is it", "Read it") }.message!!)
    }

    @Test
    fun aChatRequestCarriesPictures() {
        fun turn(url: String) = Asked.turn(Json.parseToJsonElement("""{"role":"user","content":[{"type":"image_url","image_url":{"url":${kotlinx.serialization.json.JsonPrimitive(url)}}},{"type":"text","text":"Read it"}]}""").jsonObject)
        val file = picture("wide")
        for (url in listOf(file.path, "data:image/png;base64," + Base64.getEncoder().encodeToString(file.readBytes()))) {
            val turn = turn(url)
            assertEquals("<image>Read it", turn.text)
            assertEquals(90 to 42, turn.pictures.single().let { it.width to it.height })
        }
        assertTrue("nothing is fetched" in assertFailsWith<IllegalArgumentException> { turn("https://example.com/a.png") }.message!!)
        assertEquals("hi", Asked.turn(Json.parseToJsonElement("""{"role":"user","content":"hi"}""").jsonObject).text)
    }

    @Test
    fun aModelThatRepeatsItselfIsNoticed() {
        val page = (100L..140L).toList()
        val sentence = (1L..12L).toList()
        fun said(times: Int, what: List<Long>) = page + (1..times).flatMap { what }
        assertEquals(page.size + sentence.size, Repeats.keep(said(7, sentence)))
        assertEquals(page.size + sentence.size, Repeats.keep(said(9, sentence) + sentence.take(5)), "stopped in the middle of it")
        assertNull(Repeats.keep(said(5, sentence)), "five rows alike are a table")
        assertNull(Repeats.keep(said(100, listOf(7L, 8L))), "empty cells")
        assertNull(Repeats.keep(page))
    }

    @Test
    fun aDimPhotoIsEvened() {
        val dim = Photo(1, 100, FloatArray(300) { (if (it / 3 < 50) 60 else 120) + (it % 3) * 10f })
        val values = (dim.evened().tensor(3, 1) { v, _ -> v.toFloat() }.floats()).toSet()
        assertEquals(setOf(0f, 255f), values)
        assertEquals(1, Photo(1, 4, FloatArray(12) { 9f }).evened().tensor(1, 1) { v, _ -> v.toFloat() }.floats().toSet().size)
    }

    @Test
    fun aTableIsNotEndedBeforeItsFirstCell() {
        val ids = listOf("<otsl>", "</otsl>", "<fcel>").withIndex().associate { (i, tag) -> tag to i + 1L }
        val tables = DocTags.Tables { ids[it] }
        assertNull(tables.not)
        tables.wrote(1); tables.wrote(77)
        assertEquals(2, tables.not, "it has a place and no cell")
        tables.wrote(3)
        assertNull(tables.not)
        tables.wrote(2)
        assertNull(tables.not)
        assertNull(DocTags.Tables { null }.also { it.wrote(1) }.not, "a model without such tags")
    }

    @Test
    fun docTagsReadAsText() {
        assertEquals("Invoice No. 4711\nCoffee | 27.50\nTea |  | 3", DocTags.plain(
            "<doctag><text><loc_28><loc_47><loc_169><loc_89>Invoice No. 4711</text>\n<otsl><loc_1><loc_2><loc_3><loc_4><fcel>Coffee<fcel>27.50<nl><fcel>Tea<ecel><fcel>3<nl></otsl>\n</doctag>"))
        assertEquals("a < b and List<T> stays", DocTags.plain("<text>a < b and List<T> stays</text>"))
    }

    @Test
    fun theProjectorGoesWithItsModel() {
        val one = file("one/SmolVLM-Q8_0.gguf"); val f16 = file("one/mmproj-SmolVLM-f16.gguf"); file("one/mmproj-SmolVLM-Q8_0.gguf")
        assertEquals(f16.name, PicturePrograms.projectorOf(one)?.name)
        assertEquals(one.absoluteFile, GgufPrograms.find(one.parent)?.file, "the projector is no model")
        val a = file("two/a-Q8_0.gguf"); file("two/b-Q8_0.gguf"); val ofB = file("two/mmproj-b-f16.gguf")
        assertNull(PicturePrograms.projectorOf(a), "it is another model's")
        assertEquals(ofB.name, PicturePrograms.projectorOf(File(tmp, "two/b-Q8_0.gguf"))?.name)
        assertNull(PicturePrograms.projectorOf(file("three/a.gguf")))
        fun files(vararg names: String) = HfListing.fromRepoFiles(names.map { HfFile(it, 100) }).defaultPick()!!.files.map { it.path }
        assertEquals(listOf("SmolVLM-256M-Q8_0.gguf", "mmproj-SmolVLM-256M-f16.gguf"), files("SmolVLM-256M-Q8_0.gguf", "mmproj-SmolVLM-256M-Q8_0.gguf", "mmproj-SmolVLM-256M-f16.gguf"))
        assertEquals(listOf("gemma-Q8_0.gguf"), files("gemma-Q8_0.gguf", "mmproj-gemma-f16.gguf"), "one that isn't read is no download")
    }

    /** The whole way: VEKTOR_TEST_PICTURE_GGUF, a GGUF with its projector beside it, reads VEKTOR_TEST_PICTURE (several between ;) and says of the first VEKTOR_TEST_PICTURE_SAYS */
    @Test
    fun aPictureIsReadOptIn() {
        val path = System.getenv("VEKTOR_TEST_PICTURE_GGUF")?.takeIf { File(it).isFile }
        assumeTrue("VEKTOR_TEST_PICTURE_GGUF names no .gguf; set it to run this", path != null)
        val opened = InitModelOptimized.open(path!!, say = ::println) as Optimized.TextOnExecuTorch
        opened.session.use { model ->
            val pictures = System.getenv("VEKTOR_TEST_PICTURE").split(";")
            for (ask in pictures + "Say hello.") {
                val began = System.nanoTime()
                val answer = model.inference(ask).single()
                println("ANSWER in ${(System.nanoTime() - began) / 1_000_000} ms:\n$answer")
                if (ask == pictures.first()) System.getenv("VEKTOR_TEST_PICTURE_SAYS")?.split("|")?.forEach { assertTrue(it in answer, "\"$it\" isn't in the answer") }
            }
        }
        assertTrue(ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, File(path).nameWithoutExtension).resolve(PictureRules.FILE).isFile)
    }
}
