package org.example.project.components.terminal.initModelOptimized

import vektor.shape
import vektor.floats
import vektor.tensorOf
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.ModelFile
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.conversion.NativeSessions
import org.example.project.components.terminal.conversion.OnnxMerges
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.initModel.ModelFixtures.IN
import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.OUT
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import modelrt.convert.ConversionException
import modelrt.convert.ExportDType
import modelrt.convert.PteBackend
import modelrt.convert.PythonEnv
import modelrt.python.PythonWorker
import vektor.InteractionModel
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNotSame
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * initModelOptimized and convertModel, the way a script calls them. The first part needs nothing outside: the formats, the
 * options and every refusal, each of which must leave nothing open and start no conversion. The rest converts for real
 * with AmieConversion (found at MODELRT_ROOT, else ~/GitHubRepository/AmieConversion) and runs on ExecuTorch; it is
 * skipped when the converters' environments aren't there. Its conversions are cached in build/test-modelrt-cache, so
 * only the first run of the suite starts Python.
 *
 * initModelOptimized digests a model and goes where AmieConversion's rules send it: ExecuTorch when the route is open, ONNX
 * Runtime (initModel's model) for ONNX it rules out, saying why.
 */
class InitModelOptimizedTest {
    private val vektor: ScriptLogger = ModelFixtures.script()

    /** initModelOptimized's model, which must be on ExecuTorch */
    private fun optim(file: File): NativeModel = assertIs<NativeModel>(vektor.initModelOptimized(file), "$file should run on ExecuTorch")

    private fun optim(name: String, inputShape: LongArray? = null, backend: String = "xnnpack", sequenceLength: Int = 128): NativeModel =
        assertIs<NativeModel>(vektor.initModelOptimized(name, inputShape, backend, sequenceLength = sequenceLength), "$name should run on ExecuTorch")

    private fun opened(what: String, say: (String) -> Unit): NativeModel =
        assertIs<Optimized.OnExecuTorch>(InitModelOptimized.open(what, say = say)).model

    // ---- Without the converters ----

    @Test
    fun convertModelConvertsToEveryTarget() {
        assertEquals(ModelFile.targets.toSet(), vektor.convert.entries.map { it.file }.toSet())
        vektor.convert.entries.forEach { assertEquals(it.name.lowercase(), it.file.word) }
    }

    @Test
    fun formatsByExtension() {
        assertEquals(ModelFile.ONNX, ModelFile.of(File("a/model.onnx")))
        assertEquals(ModelFile.PROGRAM, ModelFile.of(File("program.PT2")))
        assertEquals(ModelFile.PTE, ModelFile.of(File("model.pte")))
        assertEquals(null, ModelFile.of(File("model.ptd")))
        assertEquals(ModelFile.TORCHSCRIPT, ModelFile.of(File("model.pt")))
        assertEquals(null, ModelFile.of(File("model.safetensors")))
        assertTrue(ModelFile.ONNX.opens && ModelFile.PROGRAM.opens && ModelFile.TORCHSCRIPT.opens && ModelFile.PTE.opens)
        assertTrue(!ModelFile.COREML.opens && !ModelFile.AOTI.opens)
    }

    @Test
    fun optionsAreCheckedBeforeAnythingRuns() {
        val default = OptimOptions.of(null, "xnnpack", "float32")
        assertEquals(OptimOptions(), default)
        assertEquals(PteBackend.PORTABLE, OptimOptions.of(null, " Portable ", "float32").backend)
        assertEquals(ExportDType.FLOAT16, OptimOptions.of(null, "xnnpack", "FLOAT16").dtype)
        assertEquals(OptimOptions(longArrayOf(1, 4)), OptimOptions.of(longArrayOf(1, 4), "xnnpack", "float32"))
        assertTrue(assertFailsWith<IllegalArgumentException> { OptimOptions.of(null, "vulkan", "float32") }.message!!.contains("xnnpack"))
        assertTrue(assertFailsWith<IllegalArgumentException> { OptimOptions.of(null, "xnnpack", "int8") }.message!!.contains("float32"))
        assertFailsWith<IllegalArgumentException> { OptimOptions.of(longArrayOf(1, 0), "xnnpack", "float32") }
        assertFailsWith<IllegalArgumentException> { OptimOptions.of(longArrayOf(), "xnnpack", "float32") }
        // Through the script: refused before a model is looked for
        assertFailsWith<IllegalArgumentException> { vektor.initModelOptimized("no-such-model", backend = "vulkan") }
        assertFailsWith<IllegalArgumentException> { vektor.convertModel("no-such-model", vektor.convert.PTE, dtype = "int8") }
    }

    @Test
    fun whatIsNoConvertibleModelIsRefusedWithNothingOpened() {
        ModelFixtures.importedFolder("optim-tflite", mapOf("model.tflite" to ByteArray(64) { 1 }))
        val before = ModelFixtures.held()
        val open = NativeSessions.all.size
        val refusals = mapOf(
            "greeter.jar" to "package jar",
            "optim-nothing-here" to "no model of that name",
            "optim-tflite" to "no ONNX",
            File(ModelFixtures.folders.amp, "optim-missing/model.onnx").path to "no model at",
        )
        refusals.forEach { (name, why) ->
            val e = assertFailsWith<IllegalArgumentException>(name) { if (File(name).isAbsolute) vektor.initModelOptimized(File(name)) else vektor.initModelOptimized(name) }
            assertTrue(e.message!!.contains(why) && e.message!!.contains("initModelOptimized"), "$name: ${e.message}")
            val c = assertFailsWith<IllegalArgumentException>(name) { if (File(name).isAbsolute) vektor.convertModel(File(name), vektor.convert.PTE) else vektor.convertModel(name, vektor.convert.PTE) }
            assertTrue(c.message!!.contains(why) && c.message!!.contains("convertModel"), "$name: ${c.message}")
        }
        val after = ModelFixtures.held()
        assertEquals(before.ortSessions, after.ortSessions)
        assertEquals(before.poolSessions, after.poolSessions)
        assertEquals(open, NativeSessions.all.size)
    }

    /** A file is a File in every call that opens or converts one; a path as text is refused with the line to write */
    @Test
    fun aPathGivenAsTextSaysTheFileToGive() {
        val calls = mapOf<String, (String) -> Any?>(
            "initModel" to { vektor.initModel(it) }, "openModel" to { vektor.openModel(it) }, "initModelForce" to { vektor.initModelForce(it) },
            "initModelOptimized" to { vektor.initModelOptimized(it) }, "openModelOptimized" to { vektor.openModelOptimized(it) }, "initModelOptimizedForce" to { vektor.initModelOptimizedForce(it) },
            "convertModel" to { vektor.convertModel(it, vektor.convert.PTE) }, "adapter" to { vektor.adapter("a", it) },
        )
        calls.forEach { (call, ask) ->
            val said = assertFailsWith<IllegalArgumentException>(call) { ask("./left.onnx") }.message!!
            assertTrue(said.startsWith("$call(") && "File(\"./left.onnx\")" in said, said)
        }
        // A model that is called like a file is still opened by its name
        ModelFixtures.importedFolder("named.onnx", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        assertEquals("named.onnx", ModelChecks.nameOnly(" named.onnx ", "initModel"))
        assertEquals("tools.jar", ModelChecks.nameOnly("tools.jar", "initModel"))
    }

    @Test
    fun convertModelRefusesRoutesNothingTakes() {
        // A compiled .pte has no graph left: nothing converts out of it, and that is said before any Python starts
        val pte = File(ModelFixtures.folders.amp, "optim-compiled/model.pte").apply { parentFile.mkdirs(); writeBytes(ByteArray(32) { 3 }) }
        vektor.convert.entries.forEach { to ->
            val e = assertFailsWith<IllegalArgumentException>("$to") { vektor.convertModel(pte, to) }
            assertTrue(e.message!!.contains("can't become"), "$to: ${e.message}")
        }
        val folder = ModelFixtures.importedFolder("optim-refused-routes", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        val sameFile = assertFailsWith<IllegalArgumentException> { vektor.convertModel("optim-refused-routes", vektor.convert.PTE, File(folder, "x.onnx")) }
        assertTrue(sameFile.message!!.contains("no .pte file"), sameFile.message)
    }

    // ---- With AmieConversion ----

    @Test
    fun theConvertersAreFound() {
        assumeConverters()
        val layout = ModelConversions.pipeline.layout
        assertTrue(Files.isDirectory(layout.onnxConverter) && Files.isDirectory(layout.pteConverter), "$layout")
        if (System.getenv("MODELRT_ROOT") == null && System.getProperty("modelrt.root") == null) {
            // Those install.sh put in the add-on folder, when they are, else a checkout's
            assertTrue(layout.root!!.toFile().canonicalPath in listOf(ModelConversions.addOn, ModelConversions.checkout).map { it.canonicalPath }, "found without MODELRT_ROOT: ${layout.root}")
        }
    }

    @Test
    fun onnxIsConvertedToPteAndAnswersAsOnnxRuntime() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-dense", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("optim-dense").use { ort ->
            optim("optim-dense").use { pte ->
                assertEquals(listOf(1L, IN.toLong()), pte.inputs.single().shape, "the open batch is pinned to 1")
                assertEquals("float32", pte.inputs.single().type)
                assertEquals(listOf(1L, OUT.toLong()), pte.outputs.single().shape)
                assertEquals(listOf("pte", "ptd"), pte.files.map { it.extension }, "a .pte and its .ptd: ${pte.files}")
                assertTrue(pte.files.all { it.length() > 0 })

                assertEquals(ort.predict(TEXT), pte.predict(TEXT))
                val expected = ort.scores(TEXT)
                val got = pte.scores(TEXT)
                assertEquals(LABELS.toSet(), got.keys, "labels from config.json")
                expected.forEach { (label, score) -> assertTrue(abs(score - got.getValue(label)) < 1e-4, "$label: ort $score, pte ${got[label]}") }

                // Tensors in, as initModel's models take them
                val row = FloatArray(IN) { it * 0.1f }
                val ortOut = ort.run(row).values.single().floats()
                val pteOut = pte.run(row).values.single()
                assertEquals(listOf(1L, OUT.toLong()), pteOut.shape)
                pteOut.floats().forEachIndexed { i, v -> assertTrue(abs(v - ortOut[i]) < 1e-4, "output $i: ort ${ortOut[i]}, pte $v") }

                @Suppress("UNCHECKED_CAST")
                val status = pte.getStatus() as Map<String, Any>
                assertEquals("executorch", status["runtime"])
                assertEquals("executorch", pte.runtime)
                assertEquals("xnnpack", status["backend"])
            }
        }
    }

    @Test
    fun aProgramIsOpenOnceHoweverOftenItIsAskedFor() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-once", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 7)))
        val open = NativeSessions.all.size
        val first = optim("optim-once")
        val said = mutableListOf<String>()
        repeat(3) { assertSame(first, opened("optim-once") { said += it }, "the program already open is used") }
        assertSame(first, optim(ModelConversions.source("optim-once", "test").file), "by its path too")
        assertEquals(open + 1, NativeSessions.all.size, "one session listed, not one per call")
        assertTrue(said.any { it.contains("is already open as #${first.id}") }, "$said")
        first.close()
        // Once closed, the next call opens it again
        optim("optim-once").use { again ->
            assertNotSame(first, again)
            assertEquals(open + 1, NativeSessions.all.size)
        }
        assertEquals(open, NativeSessions.all.size)
    }

    @Test
    fun ortStaticKeepsItAndOrtClosableClosesOnlyWhatItOpened() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-scoped", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 8)))
        ModelFixtures.importedFolder("optim-closable", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 9)))
        val kept = vektor.ortStatic("optim-static") { optim("optim-scoped") }
        // A run again of the block gets the kept program
        assertSame(kept, vektor.ortStatic("optim-static") { optim("optim-scoped") })
        // Open before the closable block: used there and left open
        vektor.ortClosable { assertSame(kept, optim("optim-scoped")) }
        assertTrue(!kept.closed, "a closable block doesn't close what it didn't open")
        // Opened in the closable block: closed with it
        val inside = vektor.ortClosable { optim("optim-closable") }
        assertTrue(inside.closed, "closed when its block ended")
        assertTrue(NativeSessions.all.none { it === inside })
        assertEquals(1, OrtScopes.free("optim-static"))
        assertTrue(kept.closed, "freed with its static scope")
    }

    @Test
    fun theFirstOpenIsCheckedAgainstOnnxRuntimeAndRecorded() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-checked", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 2)))
        // A record of an earlier run of the suite would spare it the check
        val source = ModelConversions.source("optim-checked", "test")
        ModelChecks.forget(InitModelOptimized.targetOf(source, ModelConversions.pteOf(source).pte.toFile()))
        val said = mutableListOf<String>()
        opened("optim-checked") { said += it }.use { m ->
            val record = ModelChecks.recordOf(InitModelOptimized.targetOf(m.source!!, m.file))
            assertNotNull(record, "the check is recorded under the program: $said")
            assertTrue(record.passed, "${record.reason}")
            assertTrue(record.steps.any { it.contains("executorch matches onnxruntime") }, "compared with its ONNX: ${record.steps}")
            assertTrue(said.any { it.contains("onnx v") && it.contains("opsets") }, "the digest is said: $said")
            assertTrue(record.steps.any { it.contains("takes input [1, $IN]") }, "and checked as initModel checks: ${record.steps}")
            assertTrue(said.any { it.startsWith("initModelOptimized:") && it.contains("passed its check") }, "$said")
        }
    }

    @Test
    fun aSecondOpenConvertsNothing() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-cached", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 3)))
        optim("optim-cached").close()
        val before = ModelConversions.pipeline.conversionsRun
        val said = mutableListOf<String>()
        opened("optim-cached") { said += it }.use { it.predict(TEXT) }
        assertEquals(before, ModelConversions.pipeline.conversionsRun, "no conversion ran: $said")
        assertTrue(said.any { it.contains("AMP/models/ptdPte/optim-cached/optim-cached.pte") && it.contains("not converted") }, "$said")
        assertTrue(said.none { it.contains("passed its check") }, "checked once, not on every open: $said")
    }

    @Test
    fun openModelOptimizedOpensWhatIsMarkedWithoutTheConverters() {
        assumeConverters()
        val dir = ModelFixtures.importedFolder("optim-open", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 13)))
        File(dir, "model.onnx").setLastModified(System.currentTimeMillis())
        val never = assertFailsWith<ModelNotCheckedException> { vektor.openModelOptimized("optim-open") }
        assertTrue("never checked" in never.message!! && "initModelOptimized(\"optim-open\")" in never.message!!, never.message)
        val expected = optim("optim-open").use { it.scores(TEXT) }
        val layout = ModelConversions.layout
        // Neither call digests, plans or converts it again: with no converters to be found, they open it all the same
        ModelConversions.layout = { throw ConversionException("the converters were asked for") }
        ModelConversions.reset()
        try {
            assertEquals(expected, assertIs<NativeModel>(vektor.openModelOptimized("optim-open")).use { it.scores(TEXT) })
            assertEquals(expected, optim("optim-open").use { it.scores(TEXT) })
        } finally {
            ModelConversions.layout = layout
            ModelConversions.reset()
        }
        assertFailsWith<ModelNotCheckedException>("other options are another program") { vektor.openModelOptimized("optim-open", backend = "portable") }
        File(dir, "model.onnx").setLastModified(1_000_000_000_000)
        assertTrue("have changed" in assertFailsWith<ModelNotCheckedException> { vektor.openModelOptimized("optim-open") }.message!!)
    }

    @Test
    fun aProgramIsTerminatedByItsModelsName() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-named", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 16)))
        val ort = vektor.initModel("optim-named")
        val pte = optim("optim-named")
        assertEquals(2, vektor.terminate("optim-named"), "on both runtimes: ${org.vektor.api.VInterp.sessions()}")
        listOf(ort, pte).forEach { m -> assertFailsWith<Exception> { m.predict(TEXT) } }
        val again = optim("optim-named")
        assertTrue(vektor.terminate("all") >= 1)
        assertFailsWith<Exception>("all is ExecuTorch's too") { again.predict(TEXT) }
    }

    @Test
    fun openModelOptimizedGoesToOnnxRuntimeWhereInitModelOptimizedDid() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-open-ort", emptyMap()) { fixture("custom_domain", File(it, "model.onnx")) }
        vektor.initModelOptimized("optim-open-ort").close()
        vektor.openModelOptimized("optim-open-ort").use { assertTrue(it !is NativeModel && it.run(FloatArray(3) { 0.5f }).isNotEmpty()) }
    }

    @Test
    fun initModelOptimizedForceRunsAProgramThatFailsItsCheck() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-force", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 14, nan = true)))
        assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-force"), "it fails its check")
        assertIs<NativeModel>(vektor.initModelOptimizedForce("optim-force")).use { assertEquals(OUT, it.run(FloatArray(IN)).values.single().floats().size) }
        assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-force"), "forcing it marked nothing")
        // Never tested: forced first, and the check still runs when it is asked for
        ModelFixtures.importedFolder("optim-force-new", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 15)))
        ModelChecks.forget(InitModelOptimized.targetOf(ModelConversions.source("optim-force-new", "test"), File(ModelConversions.homeOf(ModelConversions.source("optim-force-new", "test"), ModelFile.PTE), "optim-force-new.pte")))
        val file = assertIs<NativeModel>(vektor.initModelOptimizedForce("optim-force-new")).use { it.file }
        val target = InitModelOptimized.targetOf(ModelConversions.source("optim-force-new", "test"), file)
        assertNull(ModelChecks.recordOf(target))
        optim("optim-force-new").close()
        assertTrue(ModelChecks.isChecked(target))
    }

    @Test
    fun itIsKeptInPtdPteAndConvertedAgainOnlyWhenItsSourceReallyChanged() {
        assumeConverters()
        val onnxDir = ModelFixtures.importedFolder("optim-kept", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 4)))
        assertEquals(File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.ONNX), "optim-kept"), onnxDir, "an ONNX is sorted into onnx/")
        val home = File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "optim-kept")
        val first = optim("optim-kept")
        assertEquals(File(home, "optim-kept.pte").canonicalPath, first.file.canonicalPath, "kept in AMP/models/ptdPte/<name>")
        assertTrue(File(home, "optim-kept.ptd").isFile && File(home, "optim-kept.pte.conversion.json").isFile && File(home, "config.json").isFile)
        first.close()
        val log = ModelFixtures.folders.changesLog
        val logged = { log.readLines().filter { "optim-kept" in it } }
        assertTrue(logged().last().contains("converted AMP/models/onnx/optim-kept/model.onnx -> AMP/models/ptdPte/optim-kept/optim-kept.pte"), "${logged()}")

        // Touched: another time, the same bytes. Read whole and found the same: not converted, and logged as checked
        val onnx = File(onnxDir, "model.onnx")
        onnx.setLastModified(onnx.lastModified() - 60_000)
        var before = ModelConversions.pipeline.conversionsRun
        optim("optim-kept").close()
        assertEquals(before, ModelConversions.pipeline.conversionsRun)
        assertTrue(logged().last().contains("checked") && logged().last().contains("content the same"), "${logged()}")

        // Without a .ptd, as a model with no weights was once converted: the runtime refuses that, so it is converted again
        val record = File(home, "optim-kept.pte.conversion.json")
        record.writeText(record.readText().replace(Regex("\"optim-kept\\.ptd\",?\\s*"), ""))
        File(home, "optim-kept.ptd").delete()
        optim("optim-kept").close()
        assertTrue(File(home, "optim-kept.ptd").isFile && "optim-kept.ptd" in record.readText(), "${logged()}")
        assertTrue(logged().any { "without a .ptd" in it }, "${logged()}")

        // Changed: converted again, in place, with what changed in the log
        onnx.writeBytes(ModelFixtures.denseOnnx(seed = 5))
        before = ModelConversions.pipeline.conversionsRun
        val again = optim("optim-kept")
        assertTrue(ModelConversions.pipeline.conversionsRun > before, "converted again")
        assertEquals(File(home, "optim-kept.pte").canonicalPath, again.file.canonicalPath)
        assertNotSame(first, again)
        again.close()
        val changed = logged().dropLast(1).last()
        assertTrue(changed.contains("changed") && changed.contains("model.onnx changed") && changed.contains("sha256"), "${logged()}")
        assertTrue(logged().last().contains("in place of the one before"), "${logged()}")
    }

    @Test
    fun aPteInPtdPteIsUsedAsItIs() {
        assumeConverters()
        // A program converted elsewhere, put in ptdPte/ by hand, with no record: never converted
        ModelFixtures.importedFolder("optim-made", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 6)))
        val made = optim("optim-made").also { it.close() }.files
        ModelFixtures.forget("optim-byhand")
        val dir = File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "optim-byhand").apply { mkdirs() }
        made.filter { !it.name.endsWith(".conversion.json") }.forEach { it.copyTo(File(dir, it.name.replace("optim-made", "model")), overwrite = true) }
        val before = ModelConversions.pipeline.conversionsRun
        optim("optim-byhand").use { model ->
            assertEquals(File(dir, "model.pte").canonicalPath, model.file.canonicalPath)
            assertEquals(before, ModelConversions.pipeline.conversionsRun)
        }
    }

    @Test
    fun shapesAreFixedByTheConversion() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-shapes", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        optim("optim-shapes").use { m ->
            val batch = assertFailsWith<IllegalArgumentException> { m.run(mapOf("input" to tensorOf(FloatArray(2 * IN), 2, IN.toLong()))) }
            assertTrue(batch.message!!.contains("fixed when it was converted"), batch.message)
            assertFailsWith<IllegalArgumentException> { m.run(FloatArray(IN + 1)) }
            assertFailsWith<IllegalArgumentException> { m.run(mapOf("input" to "text")) }
            assertFailsWith<IllegalArgumentException> { m.run(mapOf("nope" to FloatArray(IN), "other" to FloatArray(IN))) }
            assertFailsWith<IllegalArgumentException> { m.inference("0.1 0.2") }
            // Still answers after every refusal
            assertTrue(m.predict(TEXT) in LABELS)
        }
        // A batch of two when it is converted for one
        optim("optim-shapes", inputShape = longArrayOf(2, IN.toLong())).use { m ->
            assertEquals(listOf(2L, IN.toLong()), m.inputs.single().shape)
            val out = m.run(mapOf("input" to tensorOf(FloatArray(2 * IN) { it * 0.1f }, 2, IN.toLong()))).values.single()
            assertEquals(listOf(2L, OUT.toLong()), out.shape)
        }
    }

    @Test
    fun thePortableBackendAnswersTheSame() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-portable", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 4)))
        optim("optim-portable").use { xnn ->
            optim("optim-portable", backend = "portable").use { portable ->
                assertEquals("portable", portable.options!!.backend.cliName)
                assertTrue(xnn.file != portable.file, "each backend is a program of its own")
                val a = xnn.scores(TEXT)
                portable.scores(TEXT).forEach { (label, s) -> assertTrue(abs(s - a.getValue(label)) < 1e-4, "$label: $s vs ${a[label]}") }
            }
        }
    }

    @Test
    fun aProgramThatAnswersNaNGoesToOnnxRuntimeWhoseCheckRefusesItToo() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-nan", mapOf("model.onnx" to ModelFixtures.denseOnnx(nan = true)))
        val open = NativeSessions.all.size
        val said = mutableListOf<String>()
        val optimized = InitModelOptimized.open("optim-nan", say = { said += it })
        val fallback = assertIs<Optimized.OnOnnxRuntime>(optimized, "a program that fails its check isn't used: $said")
        assertTrue(fallback.reasons.single().contains("NaN"), fallback.reasons.toString())
        assertEquals(open, NativeSessions.all.size, "the refused program was closed")
        // Its files are removed, not kept answering wrong; the folder too, with only the carried side files left in it
        val home = ModelConversions.homeOf(ModelConversions.source("optim-nan", "test"), ModelFile.PTE)
        assertTrue(home.listFiles().orEmpty().none { it.extension in setOf("pte", "ptd", "json") && it.name != "config.json" }, "removed: ${home.list()?.toList()}")
        assertTrue(said.any { it.contains("was removed") }, said.toString())
        // The second time it goes to ONNX Runtime from the note, converting nothing
        val before = ModelConversions.pipeline.conversionsRun
        val again = assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-nan"))
        assertTrue(again.reasons.single().contains("was removed") && again.reasons.single().contains("NaN"), again.reasons.toString())
        assertEquals(before, ModelConversions.pipeline.conversionsRun, "a program noted as failed is not converted again")
        // Through the script: on ONNX Runtime, initModel's own check refuses a model that answers NaN
        val e = assertFailsWith<ModelCheckFailedException> { vektor.initModelOptimized("optim-nan") }
        assertTrue(e.reason.contains("NaN"), e.reason)
    }

    @Test
    fun aTextModelWithTwoInt64InputsRunsOnExecuTorchWithItsTokenizer() {
        assumeConverters()
        // As mmBERT: input_ids and attention_mask with open [batch, sequence], float16 weights, opset 18
        ModelFixtures.importedFolder("optim-text", emptyMap(), labels = null) { folder ->
            fixture("text_encoder", File(folder, "onnx/model.onnx"))
            fixture("tokenizer", File(folder, "tokenizer.json"))
        }
        val said = mutableListOf<String>()
        val source = ModelConversions.source("optim-text", "test")
        ModelChecks.forget(InitModelOptimized.targetOf(source, ModelConversions.pteOf(source).pte.toFile()))
        opened("optim-text") { said += it }.use { m ->
            assertEquals(listOf("input_ids", "attention_mask"), m.inputs.map { it.name }, "named from the conversion")
            assertEquals(listOf(listOf(1L, 128L), listOf(1L, 128L)), m.inputs.map { it.shape }, "batch 1, a sequence of 128: $said")
            assertEquals(listOf("int64", "int64"), m.inputs.map { it.type })
            assertTrue(m.takesText)
            assertTrue(m.inference("hello this is text").single().startsWith("vector of 8 numbers"))
            m.answer("hello this is text") { v -> assertEquals(1.0, v.sumOf { it.toDouble() * it }, 1e-4) }
            assertTrue(said.any { it.contains("input_ids int64 [batch, sequence]") }, "the digest: $said")
            assertTrue(said.any { it.contains("input_ids int64 [1, 128]") && it.contains("attention_mask int64 [1, 128]") }, "the rules' shapes: $said")
            assertTrue(said.any { it.contains("executorch matches onnxruntime") && it.contains("float16") }, "checked against ONNX Runtime: $said")
        }
    }

    @Test
    fun onnxTheRulesRuleOutRunsOnOnnxRuntimeAndSaysWhy() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-custom", emptyMap()) { fixture("custom_domain", File(it, "model.onnx")) }
        val before = ModelConversions.pipeline.conversionsRun
        val fallback = assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-custom"))
        assertTrue(fallback.reasons.any { it.contains("com.microsoft") }, fallback.reasons.toString())
        assertEquals(before, ModelConversions.pipeline.conversionsRun, "the digest ruled it out: nothing converted")
        // Through the script: initModel's model, on ONNX Runtime
        val model: InteractionModel = vektor.initModelOptimized("optim-custom")
        model.use {
            assertTrue(it !is NativeModel, "on ONNX Runtime")
            assertEquals(3, it.run(FloatArray(3) { 0.5f }).values.single().shape.last().toInt())
        }
    }

    @Test
    fun anEightBitModelStaysOnOnnxRuntimeUnconverted() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-8bit", emptyMap()) { fixture("eight_bit", File(it, "model.onnx")) }
        val before = ModelConversions.pipeline.conversionsRun
        val kept = assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-8bit"))
        assertTrue(kept.kept && kept.reasons == listOf(InitModelOptimized.FASTER_THERE), "$kept")
        assertEquals(before, ModelConversions.pipeline.conversionsRun, "nothing converted")
        val model: InteractionModel = vektor.initModelOptimized("optim-8bit")
        model.use {
            assertTrue(it !is NativeModel, "on ONNX Runtime")
            assertEquals(4, it.run(FloatArray(4) { 0.5f }).values.single().shape.last().toInt())
        }
    }

    @Test
    fun aTextGeneratorStaysOnOnnxRuntimeAndConvertsWithoutItsCache() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-writer", emptyMap(), labels = null) { folder ->
            fixture("decoder", File(folder, "onnx/model.onnx"))
            fixture("tokenizer", File(folder, "tokenizer.json"))
            File(folder, "config.json").writeText("""{"architectures":["LlamaForCausalLM"],"model_type":"llama","vocab_size":14}""")
        }
        val before = ModelConversions.pipeline.conversionsRun
        val kept = assertIs<Optimized.OnOnnxRuntime>(InitModelOptimized.open("optim-writer"))
        assertTrue(kept.kept && kept.reasons == listOf(InitModelOptimized.CACHE_THERE), "$kept")
        assertEquals(before, ModelConversions.pipeline.conversionsRun, "nothing converted")
        val out = Files.createTempDirectory("writer").toFile()
        try {
            val made = vektor.convertModel("optim-writer", vektor.convert.PTE, output = out)
            assertTrue(made.checks.any { "executorch matches onnxruntime on [[1, 512], [1, 512]]" in it }, "for 512 tokens, as a GGUF: ${made.checks}")
            val source = vektor.initModel("optim-writer")
            val converted = vektor.initModelOptimized(made.file)
            assertEquals(setOf("run", "chat", "generate"), converted.abilities)
            // The likeliest words, one after another: the cache of one and the whole text again of the other say the same
            val asked = """{"messages":[{"role":"user","content":"hello this is text"}],"max_tokens":6,"temperature":0}"""
            assertEquals(source.answer(asked), converted.answer(asked))
            listOf(source, converted).forEach { it.close() }
        } finally {
            out.deleteRecursively()
        }
    }

    @Test
    fun eightBitModelsAreMerged() {
        assumeConverters()
        val dir = Files.createTempDirectory("merge-8bit").toFile()
        try {
            val parts = listOf("a", "b").map { n -> File(dir, "$n.onnx").let { fixture("eight_bit", it); OnnxMerges.Part(n, it) } }
            val done = OnnxMerges.merge(parts, File(dir, "out/ab.onnx"))
            val record = done.record.readText()
            assertEquals(3, Regex("\"initModelOptimized\": *\"onnxruntime\"").findAll(record).count(), record)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun byPathAndClosedForGood() {
        assumeConverters()
        val file = ModelFixtures.onnxFile("optim-loose.onnx")
        val m = optim(file)
        assertEquals("optim-loose", m.name)
        assertTrue(NativeSessions.all.any { it.id == m.id }, "listed while open")
        assertEquals(OUT, m.run(FloatArray(IN) { 0.5f }).values.single().shape.last().toInt())
        m.close()
        m.close()
        assertTrue(NativeSessions.all.none { it.id == m.id }, "gone once closed")
        assertFailsWith<IllegalStateException> { m.predict(TEXT) }
    }

    @Test
    fun convertModelWritesAPteThatInitModelOptimizedOpens() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-manual", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 5)))
        val converted = vektor.convertModel("optim-manual", vektor.convert.PTE)
        assertEquals(ModelFile.PTE, converted.format)
        assertEquals(File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "optim-manual/optim-manual.pte").canonicalPath, converted.file.canonicalPath)
        assertEquals(listOf("optim-manual.pte", "optim-manual.ptd", "optim-manual.meta.json"), converted.files.map { it.name })
        assertTrue(converted.files.all { it.length() > 0 })
        assertTrue(converted.checks.any { it.contains("executorch matches onnxruntime") }, "checked against its ONNX: ${converted.checks}")
        assertTrue(File(converted.file.parentFile, "config.json").isFile, "its labels go with it")

        // A .pte opens as it is: no conversion
        val before = ModelConversions.pipeline.conversionsRun
        vektor.initModel("optim-manual").use { ort ->
            optim(converted.file).use { pte ->
                assertEquals(ModelFile.PTE, pte.source!!.format)
                assertEquals(ort.predict(TEXT), pte.predict(TEXT))
            }
        }
        assertEquals(before, ModelConversions.pipeline.conversionsRun)

        // To a folder of the caller's
        val out = Files.createTempDirectory("convertModel").toFile()
        try {
            val there = vektor.convertModel("optim-manual", vektor.convert.PTE, out)
            assertEquals(File(out, "optim-manual.pte"), there.file)
            assertTrue(File(out, "optim-manual.ptd").isFile)
        } finally {
            out.deleteRecursively()
        }
    }

    @Test
    fun convertModelWritesAProgramThatInitModelOptimizedTakesOnToPte() {
        assumeConverters()
        ModelFixtures.importedFolder("optim-program", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 6)))
        val program = vektor.convertModel("optim-program", vektor.convert.PT2)
        assertEquals(ModelFile.PROGRAM, program.format)
        assertTrue(program.file.extension == "pt2" && program.file.length() > 0)
        optim(program.file).use { m ->
            assertEquals(ModelFile.PROGRAM, m.source!!.format)
            assertEquals(listOf(1L, IN.toLong()), m.inputs.single().shape)
            assertTrue(m.predict(TEXT) in LABELS)
        }
        // An ExportedProgram converts on, to a .pte
        val pte = vektor.convertModel(program.file, vektor.convert.PTE)
        assertTrue(pte.checks.any { it.contains("executorch matches pytorch") }, "a .pt2 is compared with itself in PyTorch: ${pte.checks}")
        assertTrue(program.checks.any { it.contains("initModelOptimized") }, "an ExportedProgram runs nowhere as it is; it says what checks it: ${program.checks}")
    }

    /** [function] of src/test/python/vektorcli_fixtures.py, writing [file], in AmieConversion's AOTI4onnx environment */
    private fun fixture(function: String, file: File) {
        file.parentFile.mkdirs()
        fixtures.call("vektorcli_fixtures", function, mapOf("path" to file.toPath()))
    }

    private val fixtures: PythonWorker by lazy {
        val layout = ModelConversions.pipeline.layout
        PythonEnv("fixtures", layout.onnxConverter, layout.onnxEnv.venv, layout.library.resolve("worker.py"), listOf(Path.of("src/test/python").toAbsolutePath())).worker
    }

    /** Skips the test when AmieConversion's converters or their Python environments aren't on this machine */
    private fun assumeConverters() {
        val layout = runCatching { ModelConversions.pipeline.layout }.getOrNull()
        assumeTrue("AmieConversion not found: set MODELRT_ROOT or clone it to ${ModelConversions.checkout}", layout != null)
        assumeTrue("AmieConversion's environments are missing: run its setupEnvs.sh",
            Files.isExecutable(layout!!.onnxEnv.python) && Files.isExecutable(layout.pteEnv.python))
    }
}
