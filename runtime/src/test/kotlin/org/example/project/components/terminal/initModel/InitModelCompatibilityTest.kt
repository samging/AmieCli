package org.example.project.components.terminal.initModel

import vektor.shape
import vektor.floats
import vektor.tensorOf
import org.example.project.components.terminal.initModel.ModelFixtures.IN
import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.OUT
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import vektor.InteractionModel
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelEngines
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Platform
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * Whether initModel opens what it says it opens, the way a script asks for it: every format of [ModelFormat] has what
 * is expected of it written here (a new format without an expectation fails [everyFormatHasAnExpectation]), the
 * models that run take the shapes they declare and refuse the others with the reason, and the formats that don't run
 * are refused with nothing of them left open.
 *
 * TorchScript and SavedModel files need DJL's engine natives (downloaded on a machine's first use) and a model made in
 * Python, so those runs are opt-in: VEKTOR_TEST_TORCHSCRIPT and VEKTOR_TEST_SAVEDMODEL name a file or folder.
 */
class InitModelCompatibilityTest {
    private val vektor = ModelFixtures.script()

    /** What each format is expected to do here; a format that runs on this platform opens, the others are refused */
    private enum class Expected { RUNS, RUNS_OPT_IN, RUNS_CONVERTED, REFUSED, NOT_SUPPORTED_YET }

    private fun expected(format: ModelFormat): Expected = when (format) {
        ModelFormat.ONNX -> Expected.RUNS
        ModelFormat.TORCHSCRIPT, ModelFormat.TENSORFLOW -> Expected.RUNS_OPT_IN
        ModelFormat.TFLITE -> Expected.REFUSED
        // What convertModel writes, on AmieConversion's runtimes: ConvertedFormatsTest runs them
        ModelFormat.COREML, ModelFormat.AOTI -> Expected.RUNS_CONVERTED
        is ModelFormat.Foreign -> Expected.NOT_SUPPORTED_YET
    }

    @Test
    fun everyFormatHasAnExpectation() {
        val platform = Platform.current
        ModelFormat.entries.forEach { format ->
            when (expected(format)) {
                Expected.RUNS -> assertNull(ModelEngines.missing(format), "${format.label} should run here")
                // The compatibility loaders stay in the build: DJL's PyTorch and TensorFlow 2 engines
                Expected.RUNS_OPT_IN -> {
                    assertTrue(ModelEngines.inBuild(format), "${format.label}'s DJL engine should be in the build")
                    if (platform.os == "mac" && platform.arch == "aarch64") assertNull(ModelEngines.missing(format), "${format.label} should run on $platform")
                }
                Expected.RUNS_CONVERTED -> {
                    assertTrue(ModelEngines.inBuild(format), "modelrt, which runs ${format.label}, should be in the build")
                    // Its runtime is in modelrt only when AmieConversion's runtime/dist was built first, which GitHub's test machines don't do
                    if (format == ModelFormat.COREML && platform.os == "mac") ModelEngines.missing(format).let { assertTrue(it == null || "no libpte_runtime" in it, "CoreML should run on $platform: $it") }
                    if (format == ModelFormat.COREML && platform.os != "mac") assertNotNull(ModelEngines.missing(format))
                }
                Expected.REFUSED -> assertNotNull(ModelEngines.missing(format), "${format.label} should be refused with a reason")
                Expected.NOT_SUPPORTED_YET -> {
                    assertTrue(!format.supported, "${format.label} is foreign")
                    assertTrue(ModelEngines.missing(format)!!.contains(if (format == ModelFormat.GGUF) "initModelOptimized" else "not supported yet"))
                }
            }
        }
    }

    @Test
    fun onnxByNameOnTheDefaultRuntime() {
        ModelFixtures.importedFolder("compat-default", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        // ONNX opens on ONNX Runtime, as it is
        vektor.initModel("compat-default").use { m -> assertAnswers(m) }
    }

    @Test
    fun initModelTakesNoRuntimeFlag() {
        // initModel runs every model as it is, ONNX on ONNX Runtime; converting to ExecuTorch is initModelOptimized's
        val initModels = ScriptLogger::class.java.methods.filter { it.name == "initModel" }
        assertEquals(setOf(0, 1), initModels.map { it.parameterCount }.toSet(), "initModel() and initModel(modelName) only: ${initModels.map { it.parameterTypes.toList() }}")
    }

    @Test
    fun onnxByPath() {
        val file = ModelFixtures.onnxFile()
        vektor.initModel(file).use { m ->
            assertEquals(OUT, m.run(FloatArray(IN) { 0.5f }).values.single().shape.last().toInt())
        }
    }

    @Test
    fun declaredShapesAreTaken() {
        ModelFixtures.importedFolder("compat-shapes", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("compat-shapes").use { m ->
            val input = m.inputs.single()
            assertEquals("float32", input.type)
            assertEquals(listOf(-1L, IN.toLong()), input.shape, "the batch is open, the features fixed")
            assertEquals(listOf(-1L, OUT.toLong()), m.outputs.single().shape)

            // One row, a batch of two, and the batch by name
            val one = m.run(FloatArray(IN) { it * 0.1f }).values.single()
            assertEquals(listOf(1L, OUT.toLong()), one.shape)
            val two = m.run(mapOf(input.name to tensorOf(FloatArray(2 * IN) { it * 0.1f }, 2, IN.toLong()))).values.single()
            assertEquals(listOf(2L, OUT.toLong()), two.shape)
            // A softmax head: each row sums to one
            val row = one.floats()
            assertEquals(1.0, row.sum().toDouble(), 1e-4)
        }
    }

    @Test
    fun shapesItDoesNotTakeAreRefusedWithTheReason() {
        ModelFixtures.importedFolder("compat-bad-shapes", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("compat-bad-shapes").use { m ->
            val wrongCount = assertFailsWith<IllegalArgumentException> { m.run(FloatArray(IN + 1)) }
            assertTrue(wrongCount.message!!.contains("$IN"), wrongCount.message)
            assertFailsWith<IllegalArgumentException> { m.run(mapOf("nope" to FloatArray(IN))) }
            assertFailsWith<IllegalArgumentException> { m.run(mapOf("input" to "text")) }
            val wrongText = assertFailsWith<IllegalArgumentException> { m.inference("0.1 0.2") }
            assertTrue(wrongText.message!!.contains("takes $IN values"), wrongText.message)
            // It still answers after every refusal
            assertAnswers(m)
        }
    }

    @Test
    fun tfliteIsRefusedAndNothingIsOpened() {
        ModelFixtures.importedFolder("compat-tflite", mapOf("model.tflite" to ByteArray(64) { 1 }))
        val before = ModelFixtures.held()
        val e = assertFailsWith<IllegalStateException> { vektor.initModel("compat-tflite") }
        assertTrue(e.message!!.contains("TFLite"), e.message)
        val after = ModelFixtures.held()
        assertEquals(before.ortSessions, after.ortSessions)
        assertEquals(before.poolSessions, after.poolSessions)
    }

    @Test
    fun foreignFormatsWarnAndStopWithNothingOpened() {
        val files = mapOf(
            ModelFormat.SAFETENSORS to "model.safetensors",
            ModelFormat.GGUF to "model.gguf",
            ModelFormat.KERAS to "model.h5",
            ModelFormat.PYTORCH_WEIGHTS to "pytorch_model.bin",
        )
        assertEquals(ModelFormat.entries.filterIsInstance<ModelFormat.Foreign>().toSet(), files.keys, "every foreign format has a fixture here")
        files.forEach { (format, file) ->
            val name = "compat-foreign-${format.word}"
            ModelFixtures.importedFolder(name, mapOf(file to ByteArray(256) { 7 }))
            val before = ModelFixtures.held()
            val warnings = mutableListOf<String>()
            // A GGUF runs, by the function that converts: initModel names it
            if (format == ModelFormat.GGUF) {
                assertTrue("initModelOptimized" in assertFailsWith<IllegalStateException> { vektor.initModel(name) }.message!!)
                return@forEach
            }
            assertFailsWith<NotImplementedError>("${format.label} stops at its TODO") { ImportedModels.open(name = name, warn = { warnings += it }) }
            assertTrue(warnings.single().contains(format.label), "the warning names ${format.label}: $warnings")
            // Through the script too
            assertFailsWith<NotImplementedError> { vektor.initModel(name) }
            val after = ModelFixtures.held()
            assertEquals(before.ortSessions, after.ortSessions, "${format.label} left a session open")
        }
    }

    @Test
    fun torchScriptOptIn() = djlOptIn("VEKTOR_TEST_TORCHSCRIPT")

    @Test
    fun savedModelOptIn() = djlOptIn("VEKTOR_TEST_SAVEDMODEL")

    // A model made outside: it opens on its DJL engine, says its shapes, runs on zeros of them and closes
    private fun djlOptIn(variable: String) {
        val path = System.getenv(variable)?.takeIf { File(it).exists() }
        assumeTrue("$variable names no model file or folder; set it to run this", path != null)
        vektor.initModel(path!!).use { m ->
            val input = m.inputs.firstOrNull()
            assertNotNull(input, "it says what it takes")
            val count = input.shape.orEmpty().filter { it > 0 }.fold(1L) { a, b -> a * b }.toInt()
            val out = m.run(FloatArray(count))
            assertTrue(out.isNotEmpty())
        }
    }

    private fun assertAnswers(m: InteractionModel) {
        val answers = m.inference(TEXT)
        assertEquals(OUT, answers.size, "one score per label: $answers")
        assertTrue(answers.first().substringBeforeLast(':') in LABELS, "labels from config.json: $answers")
        assertTrue(m.predict(TEXT) in LABELS)
    }
}
