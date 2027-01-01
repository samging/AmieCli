package org.example.project.components.terminal.initModel

import org.example.project.amp.AmpModelName
import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.huggingFace.HfException
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.huggingFace.HfImports
import org.example.project.components.terminal.window.controller.huggingFace.ImportedList
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.onnxModel
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Models imported from Hugging Face, the whole way a script takes them: `importFromHuggingFace("owner/repo", "name")` downloads
 * the repo's files into AMP/models/imported (checked against the Hub's hashes and sealed), and `initModel("name")`
 * opens the model and checks it before handing it over. The Hub is [FakeHub], on this machine, so the app's own
 * download runs as it runs against huggingface.co; VEKTOR_TEST_HF_REPO names a small repo of the real Hub to import too.
 */
class HuggingFaceImportTest {
    private val vektor = ModelFixtures.script()
    private lateinit var hub: FakeHub
    private val base = HfImports.base

    private val config = """{"architectures":["BertForSequenceClassification"],"id2label":{"0":"on","1":"off","2":"dim"},"label2id":{"on":0,"off":1,"dim":2}}""".toByteArray()

    @BeforeTest
    fun startHub() {
        hub = FakeHub()
        HfImports.base = hub.base
    }

    @AfterTest
    fun stopHub() {
        HfImports.base = base
        hub.close()
    }

    /** Takes away what an earlier run imported under [name], so it is downloaded again */
    private fun fresh(name: String) {
        ModelFixtures.forget(name)
        ImportedList.discard(ModelFixtures.folders, name)
    }

    @Test
    fun anImportedClassifierIsCheckedBeforeItRuns() {
        hub.repo("test-org/tiny-intents", mapOf(
            "onnx/model.onnx" to ModelFixtures.denseOnnx(seed = 1),
            "onnx/model_quantized.onnx" to ModelFixtures.denseOnnx(seed = 3),
            "config.json" to config,
            "README.md" to "# tiny".toByteArray(),
        ))
        fresh("hf-tiny")
        val said = mutableListOf<String>()
        val name = HfImports.ensure("test-org/tiny-intents", "hf-tiny", say = { said += it })
        assertEquals("hf-tiny", name)
        assertTrue("onnx/model_quantized.onnx" in hub.downloaded, "the quantized version is the one imported: ${hub.downloaded}")
        assertFalse("onnx/model.onnx" in hub.downloaded, "the full version isn't downloaded beside it: ${hub.downloaded}")
        assertEquals(emptyList(), ImportedList.verify(AmpModelName("hf-tiny", ModelFixtures.folders)), "every file is the Hub's")

        val target = ModelChecks.targetOf("hf-tiny")!!
        assertNull(ModelChecks.currentRecord(target), "not checked before its first initModel")
        vektor.initModel("hf-tiny").use { m ->
            assertEquals("model_quantized", (m as onnxModel).name)
            assertTrue(m.predict(TEXT) in LABELS, "it answers the labels of its config.json")
            assertNotNull(m.inBackground(TEXT).await(30_000), "and in the background")
        }
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(target)!!.state)
        // The check reads the model and writes nothing into its sealed folder
        assertEquals(emptyList(), ImportedList.verify(AmpModelName("hf-tiny", ModelFixtures.folders)), "the check changed none of its files")
    }

    @Test
    fun anImportedModelThatFailsItsCheckIsRefused() {
        hub.repo("test-org/broken-head", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true), "config.json" to config))
        fresh("hf-broken")
        HfImports.ensure("test-org/broken-head", "hf-broken")
        val e = assertFailsWith<ModelCheckFailedException> { vektor.initModel("hf-broken") }
        assertTrue(e.reason.contains("NaN"), e.reason)
        assertEquals(ModelChecks.FAILED, ModelChecks.currentRecord(ModelChecks.targetOf("hf-broken")!!)!!.state)
        assertFailsWith<ModelCheckFailedException> { vektor.initModel("hf-broken") }
    }

    @Test
    fun aForeignImportWarnsAndIsNotRecordedAsChecked() {
        hub.repo("test-org/weights-only", mapOf("model.safetensors" to ByteArray(512) { 1 }, "config.json" to config))
        fresh("hf-weights")
        val said = mutableListOf<String>()
        HfImports.ensure("test-org/weights-only", "hf-weights", say = { said += it })
        assertTrue(said.any { it.contains("Safetensors") }, "the import warned: $said")
        assertFailsWith<NotImplementedError> { vektor.initModel("hf-weights") }
        assertNull(ModelChecks.recordOf(ModelChecks.targetOf("hf-weights")!!), "it never opened, so nothing was checked")
    }

    private fun list(json: String): File = File.createTempFile("models", ".json").apply { deleteOnExit(); writeText(json) }

    @Test
    fun aJsonFileDescribesTheModelsToImport() {
        hub.repo("test-org/first", mapOf("onnx/model.onnx" to ModelFixtures.denseOnnx(seed = 1), "onnx/model_quantized.onnx" to ModelFixtures.denseOnnx(seed = 3), "config.json" to config))
        hub.repo("test-org/hf-second", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 2), "config.json" to config))
        listOf("hf-first", "hf-second").forEach(::fresh)
        val file = list("""{"models": [{"repo": "https://huggingface.co/test-org/first/blob/main/onnx/model.onnx", "name": "hf-first"}, "test-org/hf-second"]}""")
        assertEquals(listOf("hf-first", "hf-second"), vektor.importFromHuggingFace(file))
        assertTrue("onnx/model.onnx" in hub.downloaded && "onnx/model_quantized.onnx" !in hub.downloaded, "the file its address names: ${hub.downloaded}")
        vektor.initModel("hf-second").use { m -> assertTrue(m.predict(TEXT) in LABELS) }
        val before = hub.downloaded.size
        assertEquals(listOf("hf-first", "hf-second"), vektor.importFromHuggingFace(file))
        assertEquals(before, hub.downloaded.size, "they are there: nothing is downloaded again")
    }

    @Test
    fun aModelOfTheListThatIsNotThereDoesNotKeepTheRestOut() {
        hub.repo("test-org/hf-there", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 2), "config.json" to config))
        listOf("hf-gone", "hf-there").forEach(::fresh)
        val e = assertFailsWith<HfException> { HfImports.ensureAll(list("""["test-org/hf-gone", "test-org/hf-there"]""")) }
        assertTrue("1 of the 2 models" in e.message!! && "test-org/hf-gone: " in e.message!!, e.message)
        assertNotNull(ModelFixtures.folders.modelDir("hf-there"), "the one that is there came in")
    }

    @Test
    fun aListThatIsWrongIsRefusedBeforeAnyDownload() {
        for ((json, says) in listOf(
            "{" to "not JSON",
            """{"repo": "a/b"}""" to "\"repo\", which means nothing here",
            """{"models": "a/b"}""" to "no list of models",
            """[{"name": "x"}]""" to "model 1 has no \"repo\"",
            """["a/b", {"repo": "a/c", "nmae": "x"}]""" to "model 2 has \"nmae\"",
            """["a/b", 3]""" to "model 2: it is no text",
            """["a/b/c"]""" to "model 1: ",
            """["a/same", "b/same"]""" to "a/same and b/same would both be same",
        )) {
            val e = assertFailsWith<HfException>(json) { HfImports.ensureAll(list(json)) }
            assertTrue(says in e.message!!, "$json: ${e.message}")
        }
        assertEquals(emptyList(), hub.downloaded.toList())
        assertTrue("can't be read" in assertFailsWith<HfException> { HfImports.ensureAll(File("/none/models.json")) }.message!!)
        val file = list("[]")
        assertTrue("importFromHuggingFace(File(" in assertFailsWith<HfException> { HfImports.ensure(file.path) }.message!!, "its path as a text says what to write")
    }

    /** A real repo of huggingface.co (VEKTOR_TEST_HF_REPO, a small ONNX one): imported, opened and checked */
    @Test
    fun aRealHubImportOptIn() {
        val repo = System.getenv("VEKTOR_TEST_HF_REPO")?.takeIf { it.isNotBlank() }
        assumeTrue("VEKTOR_TEST_HF_REPO names no Hugging Face repo; set it to a small ONNX one to run this", repo != null)
        HfImports.base = HfHub.BASE
        val name = "hf-live-" + repo!!.substringAfterLast('/').lowercase().replace(Regex("[^a-z0-9._-]"), "-")
        fresh(name)
        HfImports.ensure(repo, name, say = ::println)
        vektor.initModel(name).use { m -> println("$repo answers: ${m.inference("hello there").take(3)}") }
        assertEquals(ModelChecks.CHECKED, ModelChecks.currentRecord(ModelChecks.targetOf(name)!!)!!.state)
    }
}
