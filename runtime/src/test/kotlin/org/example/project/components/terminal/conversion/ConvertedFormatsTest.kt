package org.example.project.components.terminal.conversion

import vektor.shape
import vektor.tensorOf
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.initModel.ModelFixtures.IN
import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.OUT
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelCandidate
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormats
import org.example.project.components.terminal.window.controller.modelLoaders.imported.RefusedFile
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * What convertModel writes that is no .pte, and initModel runs as it is: a CoreML .mlpackage (on macOS) and an
 * AOTInductor package, each on AmieConversion's own runtime. Each must have passed convertModel's check against its
 * ONNX, then open on initModel, pass initModel's check and answer as the ONNX does on ONNX Runtime. A .pte and an
 * ExportedProgram are refused by initModel, with the way to them.
 *
 * Converts for real: skipped when AmieConversion's environments aren't there (MODELRT_ROOT, else
 * ~/GitHubRepository/AmieConversion), CoreML off macOS, and AOTI without libaoti_runtime.
 */
class ConvertedFormatsTest {
    private val vektor: ScriptLogger = ModelFixtures.script()

    // ---- CoreML (.mlpackage) ----

    @Test
    fun anMlpackagePassesConvertModelsCheckAndRunsOnInitModel() {
        assumeRuntime(ModelFile.COREML)
        ModelFixtures.importedFolder("conv-coreml", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 11)))
        val converted = vektor.convertModel("conv-coreml", vektor.convert.MLPACKAGE)
        assertEquals(ModelFile.COREML, converted.format)
        assertEquals(File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.MLPACKAGE), "conv-coreml/conv-coreml.mlpackage").canonicalPath, converted.file.canonicalPath)
        assertTrue(converted.file.isDirectory && File(converted.file, "Manifest.json").isFile, "an .mlpackage folder: ${converted.file}")
        assertTrue(converted.checks.any { it.contains("coreml matches onnxruntime") }, "checked against its ONNX: ${converted.checks}")
        assertTrue(File(converted.file.parentFile, "config.json").isFile, "its labels go with it")
        assertTrue(ModelFormats.detectModel(converted.file) is ModelCandidate, "initModel finds it as a model")

        vektor.initModel("conv-coreml").use { ort ->
            val forget = ModelChecks.targetOf(converted.file.path)!!.also { ModelChecks.forget(it) }
            val open = NativeSessions.all.size
            vektor.initModel(converted.file).use { coreml ->
                assertIs<NativeModel>(coreml)
                assertEquals("coreml", coreml.runtime)
                assertEquals(open + 1, NativeSessions.all.size, "listed while open")
                assertEquals(listOf(1L, IN.toLong()), coreml.inputs.single().shape)
                assertEquals("float32", coreml.inputs.single().type)
                assertEquals(ort.predict(TEXT), coreml.predict(TEXT))
                val expected = ort.scores(TEXT)
                val got = coreml.scores(TEXT)
                assertEquals(LABELS.toSet(), got.keys, "labels from the config.json beside it")
                // CoreML computes in float16
                expected.forEach { (label, s) -> assertTrue(abs(s - got.getValue(label)) < 1e-2, "$label: ort $s, coreml ${got[label]}") }
                // Tensors by its own input's name, or the one value of a single input under any name
                val out = coreml.run(mapOf(coreml.inputs.single().name to FloatArray(IN) { 0.1f * it })).values.single()
                assertEquals(listOf(1L, OUT.toLong()), out.shape)
                assertEquals(out.shape, coreml.run(FloatArray(IN) { 0.1f * it }).values.single().shape)
                // Its shapes are the converted ones
                assertFailsWith<IllegalArgumentException> { coreml.run(mapOf("input" to tensorOf(FloatArray(2 * IN), 2, IN.toLong()))) }

                @Suppress("UNCHECKED_CAST")
                assertEquals("coreml", (coreml.getStatus() as Map<String, Any>)["runtime"])
                val record = ModelChecks.recordOf(forget)
                assertNotNull(record, "initModel checked it")
                assertTrue(record.passed, "${record.reason}")
            }
            assertEquals(open, NativeSessions.all.size, "closed with its block")
        }
    }

    @Test
    fun anImportedFolderWithAnMlpackageOpensOnInitModel() {
        assumeRuntime(ModelFile.COREML)
        ModelFixtures.importedFolder("conv-coreml-source", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 12)))
        val converted = vektor.convertModel("conv-coreml-source", vektor.convert.MLPACKAGE)
        // A folder with only the package and its config, as a Hub repo of CoreML would be
        ModelFixtures.importedFolder("conv-coreml-only", emptyMap()) { converted.file.copyRecursively(File(it, "model.mlpackage"), overwrite = true) }
        vektor.initModel("conv-coreml-only").use { m ->
            assertEquals("coreml", (m as NativeModel).runtime)
            assertTrue(m.predict(TEXT) in LABELS)
        }
    }

    @Test
    fun compiledFormatsAreRefusedWhereTheyDontBelong() {
        assumeRuntime(ModelFile.COREML)
        ModelFixtures.importedFolder("conv-coreml-refused", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 13)))
        val mlpackage = vektor.convertModel("conv-coreml-refused", vektor.convert.MLPACKAGE)
        // initModelOptimized makes and runs .pte only; what convertModel wrote otherwise is initModel's
        val optim = assertFailsWith<IllegalArgumentException> { vektor.initModelOptimized(mlpackage.file) }
        assertTrue(optim.message!!.contains("initModel(") && optim.message!!.contains("runs it as it is"), optim.message)
        // Nothing converts out of a compiled model
        vektor.convert.entries.forEach { to ->
            val e = assertFailsWith<IllegalArgumentException>("$to") { vektor.convertModel(mlpackage.file, to) }
            assertTrue(e.message!!.contains("compiled"), "$to: ${e.message}")
        }
    }

    // ---- AOTInductor (.pt2) ----

    @Test
    fun anAotiPackagePassesConvertModelsCheckAndRunsOnInitModel() {
        assumeRuntime(ModelFile.AOTI)
        ModelFixtures.importedFolder("conv-aoti", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 14)))
        val converted = vektor.convertModel("conv-aoti", vektor.convert.AOTI)
        assertEquals(ModelFile.AOTI, converted.format)
        assertEquals("conv-aoti.pt2", converted.file.name)
        assertEquals(ModelFile.AOTI, ModelFile.of(converted.file), "told from an ExportedProgram by its content")
        assertTrue(converted.checks.any { it.contains("aoti matches onnxruntime") }, "checked against its ONNX: ${converted.checks}")
        assertEquals(ModelFormat.AOTI, (ModelFormats.detectModel(converted.file) as ModelCandidate).format)

        vektor.initModel("conv-aoti").use { ort ->
            vektor.initModel(converted.file).use { aoti ->
                assertEquals("aoti", (aoti as NativeModel).runtime)
                assertEquals(listOf(1L, IN.toLong()), aoti.inputs.single().shape, "from the package's model_meta.json")
                assertEquals(ort.predict(TEXT), aoti.predict(TEXT))
                val expected = ort.scores(TEXT)
                aoti.scores(TEXT).forEach { (label, s) -> assertTrue(abs(s - expected.getValue(label)) < 1e-4, "$label: ort ${expected[label]}, aoti $s") }
            }
        }
    }

    // ---- What initModel refuses ----

    @Test
    fun initModelRefusesAPteAndAnExportedProgramWithTheWayToThem() {
        assumeConverters()
        ModelFixtures.importedFolder("conv-refused", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 15)))
        val pte = vektor.convertModel("conv-refused", vektor.convert.PTE)
        val program = vektor.convertModel("conv-refused", vektor.convert.PT2)
        assertIs<RefusedFile>(ModelFormats.detectModel(pte.file))
        assertIs<RefusedFile>(ModelFormats.detectModel(program.file))
        val open = NativeSessions.all.size
        val onPte = assertFailsWith<IllegalStateException> { vektor.initModel(pte.file) }
        assertTrue(onPte.message!!.contains("initModelOptimized runs it"), onPte.message)
        val onProgram = assertFailsWith<IllegalStateException> { vektor.initModel(program.file) }
        assertTrue(onProgram.message!!.contains("initModelOptimized converts it"), onProgram.message)
        assertEquals(open, NativeSessions.all.size)
    }

    /** Skips the test when AmieConversion's converters, or the runtime [format] needs, aren't on this machine */
    private fun assumeRuntime(format: ModelFile) {
        assumeConverters()
        val missing = ModelConversions.runtimeMissing(format)
        assumeTrue("${format.label} can't run here: $missing", missing == null)
    }

    private fun assumeConverters() {
        val layout = runCatching { ModelConversions.pipeline.layout }.getOrNull()
        assumeTrue("AmieConversion not found: set MODELRT_ROOT or clone it to ${ModelConversions.checkout}", layout != null)
        assumeTrue("AmieConversion's environments are missing: run its setupEnvs.sh",
            Files.isExecutable(layout!!.onnxEnv.python) && Files.isExecutable(layout.pteEnv.python))
    }
}
