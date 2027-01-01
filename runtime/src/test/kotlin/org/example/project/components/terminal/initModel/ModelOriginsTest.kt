package org.example.project.components.terminal.initModel

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.huggingFace.*
import java.io.File
import java.security.MessageDigest
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** Where a model came from, whether it is still that and what it was fine-tuned from, as a Hub of two versions says */
class ModelOriginsTest {
    private val dir = kotlin.io.path.createTempDirectory("model-origins").toFile()
    private val folders = ModelFolders(File(dir, "AMP"))
    private val repos = HashMap<Pair<String, String?>, HfRepo>()
    private var offline = false

    private val hub = object : HuggingFaceHub {
        override suspend fun fetchRepo(address: HfModelAddress): HfRepo {
            if (offline) throw HfException(HfProblem.OFFLINE, "no connection")
            return repos[address.repo to address.revision] ?: throw HfException(HfProblem.NOT_FOUND, "no ${address.repo}")
        }
        override suspend fun fetchConfig(repo: HfRepo): HfConfig? = null
        override suspend fun searchModels(text: String, format: HfSearchFormat, kind: HfSearchKind, cursors: Map<String, String>?, limit: Int, size: HfSize?): HfSearchPage = error("not asked")
        override suspend fun downloadModel(repo: HfRepo, pick: HfPick, name: String, folders: ModelFolders, onProgress: (HfProgress) -> Unit, free: (File) -> Long): File = error("not asked")
    }

    @AfterTest fun stop() { dir.deleteRecursively() }

    private fun sha(text: String) = MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).joinToString("") { "%02x".format(it) }

    private fun onHub(id: String, vararg files: Pair<String, String>, revision: String? = null, tags: List<String> = emptyList()) {
        repos[id to revision] = HfRepo(id, revision ?: "main", files.map { (p, t) -> HfFile(p, t.length.toLong(), sha(t)) }, tags = tags)
    }

    /** The model o/m of commit r1, imported: [files] as they are in the folder, their hashes kept when [hashed] */
    private fun imported(vararg files: Pair<String, String>, hashed: Boolean = true): File {
        val home = File(folders.root, "onnx/m")
        files.forEach { (p, t) -> File(home, p).apply { parentFile.mkdirs(); writeText(t) } }
        ImportedList.write(home, ImportedSource(repo = "o/m", revision = "r1", format = "onnx", files = files.map { (p, t) -> ImportedFile(p, t.length.toLong(), sha(t).takeIf { hashed }) }, downloadedAt = "2026-12-01T00:00:00Z"))
        return File(home, files.first().first)
    }

    private fun of(file: File) = ModelOrigins.of(file, folders, hub)

    @Test
    fun `an untouched file is its commit's, and the newest while main has the same`() {
        val file = imported("onnx/model.onnx" to "one", hashed = false)
        onHub("o/m", "onnx/model.onnx" to "one", revision = "r1")
        onHub("o/m", "onnx/model.onnx" to "one")
        val o = of(file)
        assertEquals(listOf("o/m", "r1", "onnx/model.onnx"), listOf(o.repo, o.revision, o.path))
        assertEquals(listOf(true, true), listOf(o.matches, o.latest), "$o")
        assertNull(o.problem)
        assertTrue("states no base model for o/m" in o.note!!)
        onHub("o/m", "onnx/model.onnx" to "two")
        assertEquals(listOf(true, false), of(file).let { listOf(it.matches, it.latest) })
    }

    @Test
    fun `a changed file, or changed weights beside it, is not the commit's`() {
        val file = imported("model.onnx" to "one", "model.onnx_data" to "weights")
        onHub("o/m", "model.onnx" to "one", "model.onnx_data" to "weights", revision = "r1")
        assertEquals(true, of(file).matches)
        val data = File(file.path + "_data").apply { writeText("trained") }
        of(file).let { assertEquals(false, it.matches); assertTrue("model.onnx_data has changed" in it.problem!!, it.problem) }
        data.delete()
        assertTrue("model.onnx_data is missing" in of(file).problem!!)
        data.writeText("weights"); file.writeText("two")
        assertTrue("SHA-256" in of(file).problem!!)
        file.delete()
        assertEquals(false to "model.onnx is missing", of(file).let { it.matches to it.problem })
    }

    @Test
    fun `without the Hub the import's own hashes tell`() {
        offline = true
        val file = imported("model.onnx" to "one")
        of(file).let { assertEquals(listOf(true, null), listOf(it.matches, it.latest)); assertTrue("source.json" in it.note!! && "no connection" in it.note!!, it.note) }
        file.writeText("two")
        of(file).let { assertEquals(false, it.matches); assertTrue("source.json lists" in it.problem!!, it.problem) }
        of(imported("model.onnx" to "one", hashed = false)).let { assertNull(it.matches); assertNull(it.problem); assertTrue("weren't checked" in it.note!!) }
    }

    @Test
    fun `a file of no import came from nowhere known`() {
        val loose = File(dir, "x.onnx").apply { writeText("x") }
        val byHand = File(folders.root, "onnx/hand/x.onnx").apply { parentFile.mkdirs(); writeText("x") }
        for (file in listOf(loose, byHand)) of(file).let { assertNull(it.repo); assertNull(it.matches); assertTrue("did not come from the Hub" in it.note!!) }
    }

    @Test
    fun `a fine-tune is found behind the models it was converted from`() {
        val file = imported("model.onnx" to "one")
        onHub("o/m", "model.onnx" to "one", tags = listOf("onnx", "base_model:o/pt", "base_model:quantized:o/pt"))
        onHub("o/pt", tags = listOf("base_model:o/base", "base_model:finetune:o/base"))
        val o = of(file)
        assertEquals("o/base", o.fineTunedFrom)
        assertEquals(listOf("o/m (quantized) o/pt", "o/pt (finetune) o/base"), o.lineage)
        onHub("o/pt")
        of(file).let { assertNull(it.fineTunedFrom); assertTrue("states no base model for o/pt" in it.note!!, it.note) }
        onHub("o/pt", tags = listOf("base_model:quantized:o/m"))
        of(file).let { assertNull(it.fineTunedFrom); assertTrue("circle" in it.note!!, it.note) }
        repos -= "o/pt" to null
        of(file).let { assertNull(it.fineTunedFrom); assertTrue("o/pt can't be read" in it.note!!, it.note) }
        for (n in 1..4) onHub("o/$n", tags = listOf("base_model:quantized:o/${n + 1}"))
        onHub("o/m", "model.onnx" to "one", tags = listOf("base_model:quantized:o/1"))
        of(file).let { assertEquals(3, it.lineage.size); assertTrue("3 steps" in it.note!!, it.note) }
    }

    /** As morsetechlab/yolov11-license-plate-detection and Xenova/distilbert-base-uncased-finetuned-sst-2-english do */
    @Test
    fun `a fine-tune that names no base is told by its tag or its name`() {
        val file = imported("model.onnx" to "one")
        onHub("o/m", "model.onnx" to "one", tags = listOf("onnx", "finetuned"))
        of(file).let { assertEquals(ModelOrigins.UNNAMED, it.fineTunedFrom); assertEquals(listOf("o/m (tagged finetuned)"), it.lineage) }
        onHub("o/m", "model.onnx" to "one", tags = listOf("base_model:quantized:o/bert-finetuned-sst-2"))
        onHub("o/bert-finetuned-sst-2")
        of(file).let { assertEquals(ModelOrigins.UNNAMED, it.fineTunedFrom); assertEquals("o/bert-finetuned-sst-2 (fine-tuned by its name)", it.lineage.last()) }
    }

    @Test
    fun `the tags are read from the Hub's answer`() {
        val info = HfJson.info("""{"id":"o/m","sha":"r1","tags":["onnx","base_model:o/b","base_model:adapter:o/b","base_model:o/c"]}""")
        assertEquals(listOf("adapter" to "o/b", "relation unstated" to "o/c"), ModelOrigins.basesOf(info.tags).map { it.relation to it.repo })
        assertEquals(emptyList(), HfJson.info("""{"id":"o/m","sha":"r1"}""").tags)
    }
}
