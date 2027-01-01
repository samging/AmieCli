package org.example.project.components.terminal.initModelOptimized

import modelrt.convert.ConversionException
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.BoundedPrograms
import org.example.project.components.terminal.conversion.ConvertedHome
import org.example.project.components.terminal.conversion.GgufPrograms
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.ModelFile
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.conversion.NativeSessions
import org.example.project.components.terminal.conversion.PairPrograms
import org.example.project.components.terminal.conversion.PicturePrograms
import org.example.project.components.terminal.conversion.ProgramFiles
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.initModel.ModelFixtures.LABELS
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.export.ScriptScan
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.Decoder
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.runtime.PictureRules
import org.example.project.components.terminal.window.controller.script.SandboxApi
import org.junit.Assume.assumeTrue
import vektor.InteractionModel
import vektor.floats
import java.io.File
import java.nio.file.Files
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
import kotlin.test.assertNotSame
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

/**
 * initModelBounded, openModelBounded and initModelBoundedForce as a script calls them. Most of it runs a small program of the
 * test resources, two linear layers on XNNPACK, so it needs ExecuTorch and no converters; the part that converts is skipped without them. What becomes of a
 * broken, half written or shared file of weights, and of a full disk, is tested where it is done: modelrt's BoundedWeightsTest
 */
class InitModelBoundedTest {
    private val vektor = ModelFixtures.script()
    private val input = FloatArray(10) { it / 10f }
    private val calls = mapOf<String, (File) -> InteractionModel>(
        "initModelBounded" to { vektor.initModelBounded(it) }, "openModelBounded" to { vektor.openModelBounded(it) }, "initModelBoundedForce" to { vektor.initModelBoundedForce(it) })

    private fun assumeExecuTorch() {
        val missing = ModelConversions.runtimeMissing(ModelFile.PTE)
        assumeTrue("ExecuTorch can't run here: $missing", missing == null)
        assumeTrue("weights are bounded on macOS and Linux", modelrt.runtime.ExecuTorchRuntime.canBound)
    }

    private fun assumeConverters() {
        assumeExecuTorch()
        val layout = runCatching { ModelConversions.pipeline.layout }.getOrNull()
        assumeTrue("AmieConversion's converters aren't here", layout != null && Files.isExecutable(layout.onnxEnv.python) && Files.isExecutable(layout.pteEnv.python))
    }

    /** The small program as AMP/models/ptdPte/[name], made anew */
    private fun program(name: String): File {
        assumeExecuTorch()
        ModelFixtures.forget(name)
        return small(File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "$name/$name.pte"))
    }

    private fun small(file: File): File = file.apply { parentFile.mkdirs(); writeBytes(InitModelBoundedTest::class.java.getResource("/packs.pte")!!.readBytes()) }
    private fun packed(pte: File): File = BoundedPrograms.packedOf(pte, emptyList())
    private fun packedIn(dir: File): List<String> = dir.listFiles { f -> f.name.endsWith(".packed") }.orEmpty().map { it.name }
    private fun InteractionModel.numbers(): FloatArray = run(input).values.single().floats()

    @AfterTest
    fun nothingIsLeftOpen() { NativeSessions.closeAll() }

    // ---- What it opens ----

    @Test
    fun itAnswersWhatInitModelOptimizedAnswers() {
        val pte = program("bounded-same")
        val expected = vektor.initModelOptimized(pte).use { assertFalse(assertIs<NativeModel>(it).bounded); it.numbers() }
        vektor.initModelBounded(pte).use { model ->
            assertTrue(assertIs<NativeModel>(model).bounded)
            repeat(3) { assertContentEquals(expected, model.numbers(), "to the bit") }
            assertEquals("executorch", model.runtime)
            @Suppress("UNCHECKED_CAST")
            assertEquals(true, (model.getStatus() as Map<String, Any>)["bounded"])
        }
    }

    @Test
    fun itsWeightsAreInAHiddenFileBesideTheProgram() {
        val pte = program("bounded-beside")
        vektor.initModelBounded(pte).use { model ->
            val file = packed(pte)
            assertEquals(pte.parentFile.canonicalFile, file.parentFile)
            assertTrue(file.isFile && file.length() > 0 && !file.canWrite(), "$file")
            assertTrue(file.name.startsWith("."), "hidden: no list, export or stamp of a model takes it for one of its files")
            assertEquals(listOf(pte.canonicalPath), (model as NativeModel).files.map { it.canonicalPath })
        }
        assertTrue(packed(pte).isFile, "kept for the next open")
    }

    @Test
    fun theNextOpenUsesTheFile() {
        val pte = program("bounded-again")
        vektor.initModelBounded(pte).close()
        val (time, bytes) = packed(pte).let { it.lastModified() to it.readBytes() }
        repeat(3) { vektor.initModelBounded(pte).use { it.numbers() } }
        assertEquals(time, packed(pte).lastModified())
        assertContentEquals(bytes, packed(pte).readBytes())
        assertEquals(1, packedIn(pte.parentFile).size)
    }

    @Test
    fun itIsOpenedByItsNameToo() {
        val pte = program("bounded-name")
        vektor.initModelBounded("bounded-name").use { byName ->
            assertSame(byName, vektor.initModelBounded(pte), "one program is open once")
            assertEquals(5, byName.numbers().size)
        }
    }

    @Test
    fun boundedAndInMemoryAreTwoSessions() {
        val pte = program("bounded-two")
        val open = NativeSessions.all.size
        val inMemory = vektor.initModelOptimized(pte)
        val bounded = vektor.initModelBounded(pte)
        assertNotSame(inMemory, bounded, "one that has its weights in memory is not what was asked for")
        assertSame(bounded, vektor.initModelBounded(pte))
        assertSame(inMemory, vektor.initModelOptimized(pte))
        assertEquals(open + 2, NativeSessions.all.size)
        inMemory.close()
        val numbers = bounded.numbers()
        bounded.close()
        assertFailsWith<Exception> { bounded.numbers() }
        vektor.initModelBounded(pte).use { assertContentEquals(numbers, it.numbers()) }
        assertEquals(open, NativeSessions.all.size)
    }

    @Test
    fun threadsThatOpenItTogetherGetOneModel() {
        val pte = program("bounded-threads")
        val pool = Executors.newFixedThreadPool(6)
        try {
            val all = List(6) { pool.submit(Callable { vektor.initModelBoundedForce(pte) }) }.map { it.get() }
            assertEquals(1, all.toSet().size)
            val expected = all.first().numbers()
            List(6) { pool.submit(Callable { List(20) { all.first().numbers() } }) }.flatMap { it.get() }.forEach { assertContentEquals(expected, it) }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun theOrtBlocksHoldIt() {
        val (kept, closed) = program("bounded-static") to program("bounded-closable")
        val model = vektor.ortStatic("bounded-scope") { vektor.initModelBounded(kept) }
        vektor.ortClosable { assertSame(model, vektor.initModelBounded(kept)) }
        assertEquals(5, model.numbers().size, "a closable block doesn't close what it didn't open")
        val inside = vektor.ortClosable { vektor.initModelBounded(closed) }
        assertTrue((inside as NativeModel).closed)
        OrtScopes.free("bounded-scope")
        assertTrue((model as NativeModel).closed)
    }

    @Test
    fun terminateEndsIt() {
        val model = vektor.initModelBounded(program("bounded-terminate"))
        assertEquals(1, vektor.terminate("bounded-terminate"))
        assertFailsWith<Exception> { model.numbers() }
    }

    // ---- Its file ----

    /** A program that gives XNNPACK nothing to pack has nothing to keep: it opens, and its file is empty */
    @Test
    fun aProgramWithoutWeightsToPackOpensToo() {
        val pte = program("bounded-nothing-to-pack").apply { writeBytes(InitModelBoundedTest::class.java.getResource("/small.pte")!!.readBytes()) }
        val expected = vektor.initModelOptimized(pte).use { it.numbers() }
        repeat(2) { vektor.initModelBounded(pte).use { assertContentEquals(expected, it.numbers()) } }
    }

    @Test
    fun aChangedProgramGetsAnotherFileAndTheOldOneGoes() {
        val pte = program("bounded-changed")
        vektor.initModelBounded(pte).close()
        val before = packed(pte)
        pte.setLastModified(1_000_000_000_000)
        assertNotEquals(before, packed(pte))
        vektor.initModelBounded(pte).use { it.numbers() }
        assertEquals(listOf(packed(pte).name), packedIn(pte.parentFile))
        assertFalse(before.exists())
    }

    @Test
    fun aProgramConvertedAgainTakesTheOldFileWithIt() {
        val pte = program("bounded-rewritten")
        vektor.initModelBounded(pte).close()
        val record = ConvertedHome.Record("pte", listOf(pte.name), "x", emptyList(), ConvertedHome.Options(null, "xnnpack", "float32", 1), "x", ConvertedHome.now(), 1.0, null)
        ConvertedHome.write(pte, record)
        assertTrue(packed(pte).isFile, "a record written again of the same program changes nothing")
        pte.setLastModified(1_000_000_000_000)
        ConvertedHome.write(pte, record)
        assertEquals(emptyList(), packedIn(pte.parentFile))
    }

    @Test
    fun aRemovedProgramTakesItWithIt() {
        val pte = program("bounded-removed")
        vektor.initModelBounded(pte).close()
        File(pte.parentFile, "notes.txt").writeText("mine")
        ModelConversions.discard(listOf(pte), "a test")
        assertEquals(listOf("notes.txt"), pte.parentFile.list()!!.toList(), "and nothing of anyone else's")
    }

    @Test
    fun aBrokenFileIsWrittenAgain() {
        val pte = program("bounded-broken")
        val expected = vektor.initModelBounded(pte).use { it.numbers() }
        packed(pte).apply { setWritable(true); writeText("half of it"); setReadOnly() }
        vektor.initModelBounded(pte).use { assertContentEquals(expected, it.numbers()) }
        assertTrue(packed(pte).length() > 10)
    }

    @Test
    fun aProgramOutsideAmpKeepsItInAmp() {
        assumeExecuTorch()
        val one = small(File(Files.createTempDirectory("mine").toFile(), "small.pte"))
        val two = small(File(Files.createTempDirectory("other").toFile(), "small.pte"))
        for (pte in listOf(one, two)) {
            vektor.initModelBounded(pte).use { it.numbers() }
            assertEquals(listOf("small.pte"), pte.parentFile.list()!!.toList(), "nothing is written beside a file of the user's")
            assertEquals(File(ModelFolders.amp.root, ".packed").canonicalFile, packed(pte).parentFile)
            assertTrue(packed(pte).isFile)
        }
        assertNotEquals(packed(one), packed(two), "of one name, in two places")
        two.setLastModified(1_000_000_000_000)
        vektor.initModelBounded(two).close()
        assertTrue(packed(one).isFile, "a change of one leaves the other's")
    }

    @Test
    fun aPathTooLongForExecuTorchKeepsItElsewhere() {
        val dir = File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "bounded-" + "long".repeat(40))
        assumeExecuTorch()
        val pte = small(File(dir, "x.pte"))
        assertTrue(packed(pte).path.toByteArray().size <= 250, packed(pte).path)
        vektor.initModelBounded(pte).use { assertTrue((it as NativeModel).bounded) }
        assertTrue(packed(pte).isFile)
        ModelFixtures.forget(dir.name)
    }

    @Test
    fun aFolderThatCannotBeWrittenIsSaid() {
        val pte = program("bounded-sealed")
        vektor.initModelOptimized(pte).close()
        pte.parentFile.setWritable(false)
        try {
            assumeTrue("root writes anywhere", !Files.isWritable(pte.parentFile.toPath()))
            val said = assertFailsWith<IllegalStateException> { vektor.initModelBounded(pte) }.message!!
            assertTrue("can't be kept in" in said && "initModelOptimized keeps them in memory" in said, said)
            assertTrue(NativeSessions.all.none { it.file == pte }, "nothing is open")
            vektor.initModelOptimized(pte).use { assertEquals(5, it.numbers().size) }
        } finally {
            pte.parentFile.setWritable(true)
        }
    }

    // ---- Marks ----

    @Test
    fun whatInitModelOptimizedCheckedOpensBoundedWithoutTheTests() {
        val pte = program("bounded-marked")
        pte.setLastModified(System.currentTimeMillis() - 5000)
        val never = assertFailsWith<ModelNotCheckedException> { vektor.openModelBounded(pte) }.message!!
        assertTrue("never checked" in never && "openModelBounded(" in never && "initModelBounded(" in never, never)
        assertTrue(packedIn(pte.parentFile).isEmpty(), "a refused one writes nothing")
        val expected = vektor.initModelOptimized(pte).use { it.numbers() }
        vektor.openModelBounded(pte).use { assertTrue((it as NativeModel).bounded); assertContentEquals(expected, it.numbers()) }
        // By its name it is another thing to check: whatever initModel would open under it
        assertFailsWith<ModelNotCheckedException> { vektor.openModelBounded("bounded-marked") }
        vektor.initModelOptimized("bounded-marked").close()
        vektor.openModelBounded("bounded-marked").close()
        pte.setLastModified(1_000_000_000_000)
        assertFailsWith<ModelNotCheckedException> { vektor.openModelBounded(pte) }
    }

    @Test
    fun whatInitModelBoundedCheckedOpensInMemoryToo() {
        val pte = program("bounded-marks")
        vektor.initModelBounded(pte).close()
        vektor.openModelOptimized(pte).use { assertFalse((it as NativeModel).bounded) }
    }

    @Test
    fun forceChecksAndMarksNothing() {
        val pte = program("bounded-force")
        pte.setLastModified(System.currentTimeMillis() - 9000)
        vektor.initModelBoundedForce(pte).use { assertTrue((it as NativeModel).bounded); assertEquals(5, it.numbers().size) }
        assertFailsWith<ModelNotCheckedException> { vektor.openModelBounded(pte) }
    }

    // ---- What it refuses ----

    /** With no converters an ONNX model runs on ONNX Runtime, which would have its weights in memory */
    @Test
    fun whatRunsOnOnnxRuntimeIsRefusedWithTheReason() {
        assumeExecuTorch()
        ModelFixtures.importedFolder("bounded-onnx", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 31)))
        val layout = ModelConversions.layout
        ModelConversions.layout = { throw ConversionException("no converters found") }
        ModelConversions.reset()
        val before = ModelFixtures.held().ortSessions
        try {
            for ((call, open) in mapOf<String, (String) -> InteractionModel>("initModelBounded" to { vektor.initModelBounded(it) }, "initModelBoundedForce" to { vektor.initModelBoundedForce(it) })) {
                val said = assertFailsWith<IllegalStateException>(call) { open("bounded-onnx") }.message!!
                assertTrue(said.startsWith("$call(\"bounded-onnx\"): it can't be bounded") && "ONNX Runtime" in said && "no converters found" in said && "initModel opens it" in said, said)
            }
            vektor.initModelOptimized("bounded-onnx").close()
            val said = assertFailsWith<IllegalStateException> { vektor.openModelBounded("bounded-onnx") }.message!!
            assertTrue(said.startsWith("openModelBounded(\"bounded-onnx\"): it can't be bounded"), said)
        } finally {
            ModelConversions.layout = layout
            ModelConversions.reset()
        }
        assertEquals(before, ModelFixtures.held().ortSessions, "nothing is opened in its place")
    }

    @Test
    fun whatIsNoModelIsRefusedInItsOwnName() {
        for ((name, why) in mapOf("greeter.jar" to "package jar", "bounded-nothing-here" to "no model of that name")) {
            val said = assertFailsWith<IllegalArgumentException>(name) { vektor.initModelBounded(name) }.message!!
            assertTrue(said.startsWith("initModelBounded(") && why in said, said)
        }
        assertFailsWith<IllegalArgumentException> { vektor.initModelBounded("no-such-model", backend = "vulkan") }
        val gone = File(ModelFixtures.folders.amp, "bounded-gone/model.pte")
        calls.forEach { (call, open) ->
            val e = assertFailsWith<Exception>(call) { open(gone) }
            assertTrue(if (call == "openModelBounded") e is ModelNotCheckedException else e is IllegalArgumentException, "$call: $e")
        }
    }

    @Test
    fun aPathGivenAsTextSaysTheFileToGive() {
        for ((call, ask) in mapOf<String, (String) -> Any?>("initModelBounded" to { vektor.initModelBounded(it) }, "openModelBounded" to { vektor.openModelBounded(it) }, "initModelBoundedForce" to { vektor.initModelBoundedForce(it) })) {
            val said = assertFailsWith<IllegalArgumentException>(call) { ask("./left.onnx") }.message!!
            assertTrue(said.startsWith("$call(") && "File(\"./left.onnx\")" in said, said)
        }
    }

    // ---- Where it is known ----

    @Test
    fun theApiKnowsTheThreeCalls() {
        val entries = SandboxApi.entries.filter { it.name in calls.keys }
        assertEquals(calls.keys.associateWith { 2 }, entries.groupingBy { it.name }.eachCount().toSortedMap(compareBy { calls.keys.indexOf(it) }).toMap(), "each by a name and by a File")
        for (call in calls.keys) assertTrue("bounded-scan" in ScriptScan.scan("""val m = $call("bounded-scan")""").models, "an export takes the model $call names")
    }

    // ---- Prompts ----

    /** A run answers a row of scores for each token it reads: a long prompt is read in parts, which changes nothing but the memory */
    @Test
    fun aLongPromptIsReadInPartsAndABoundedOneInSmallerOnes() {
        for ((bounded, part) in listOf(false to ProgramDecoder.TOKENS_AT_ONCE, true to ProgramDecoder.BOUNDED_TOKENS_AT_ONCE)) {
            for (length in listOf(1, part - 1, part, part + 1, 2 * part, 3 * part + 5)) {
                val tokens = ArrayList<Long>(); val places = ArrayList<Long>(); val sizes = ArrayList<Int>()
                val decoder = ProgramDecoder(4096, bounded) { (ids, at) ->
                    tokens += ids.toLongArray().toList(); places += at.toLongArray().toList(); sizes += ids.numel.toInt()
                    val n = ids.numel.toInt()
                    listOf(modelrt.runtime.Tensor.of(FloatArray(n * 2) { (places.last() * 10 + it - (n - 1) * 2).toFloat() }, 1, n.toLong(), 2))
                }
                val scores = decoder.step(LongArray(length) { it + 100L }, 7)
                assertEquals(List(length) { it + 100L }, tokens, "$length tokens, each once and in order")
                assertEquals(List(length) { it + 7L }, places)
                assertTrue(sizes.max() <= part && sizes.size == (length + part - 1) / part, "$length: $sizes")
                assertEquals(sizes.size, decoder.runs)
                assertEquals(listOf((length + 6) * 10f, (length + 6) * 10f + 1), scores.toList(), "the scores after the last token")
            }
        }
    }

    /** What writes text says how it runs as every other program does; getStatus() of a text model takes it from here */
    @Test
    fun aTextProgramSaysItsThreadsAndWhetherItIsBounded() {
        val files = ProgramFiles(program("bounded-details"), emptyList())
        val rules = PictureRules(side = 32, longest = 64, tokens = 4, image = 9, mean = List(3) { 0.5 }, std = List(3) { 0.5 })
        val kinds = mapOf<String, (Boolean) -> Decoder>(
            "one that rewrites" to { PairPrograms.Writer(files, 0, it) }, "one that sees" to { PicturePrograms.Reader(files, rules, it) })
        for ((kind, open) in kinds) for (bounded in listOf(false, true)) {
            val said = Engine.with(Engine(threads = 1)) { open(bounded) }.use { it.details }
            assertEquals(mapOf<String, Any>("bounded" to bounded, "threads" to 1), said, kind)
        }
    }

    // ---- With the converters ----

    @Test
    fun anOnnxModelIsConvertedOnceForBoth() {
        assumeConverters()
        ModelFixtures.importedFolder("bounded-dense", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 32)))
        val scores = vektor.initModelBounded("bounded-dense").use { model ->
            assertTrue(assertIs<NativeModel>(model).bounded)
            assertEquals(listOf("pte", "ptd"), model.files.map { it.extension })
            assertTrue(model.predict(TEXT) in LABELS)
            model.scores(TEXT)
        }
        val conversions = ModelConversions.pipeline.conversionsRun
        vektor.initModelOptimized("bounded-dense").use { assertEquals(scores, it.scores(TEXT)) }
        vektor.openModelBounded("bounded-dense").use { assertEquals(scores, it.scores(TEXT)) }
        vektor.initModel("bounded-dense").use { ort -> ort.scores(TEXT).forEach { (label, score) -> assertEquals(score, scores.getValue(label), 1e-4f) } }
        assertEquals(conversions, ModelConversions.pipeline.conversionsRun)
    }

    @Test
    fun aProgramThatFailsItsCheckIsRefusedAndForceRunsIt() {
        assumeConverters()
        ModelFixtures.importedFolder("bounded-nan", mapOf("model.onnx" to ModelFixtures.denseOnnx(seed = 33, nan = true)))
        val said = assertFailsWith<IllegalStateException> { vektor.initModelBounded("bounded-nan") }.message!!
        assertTrue("can't be bounded" in said && "failed its check" in said, said)
        val home = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, "bounded-nan")
        assertTrue(packedIn(home).isEmpty(), "the removed program's weights are gone too")
        vektor.initModelBoundedForce("bounded-nan").use { assertTrue((it as NativeModel).bounded) }
    }

    /** A GGUF of one's own (VEKTOR_TEST_GGUF): a text model answers the same bounded, in a session of its own */
    @Test
    fun aGgufAnswersTheSameOptIn() {
        val path = System.getenv("VEKTOR_TEST_GGUF")?.takeIf { File(it).isFile }
        assumeTrue("VEKTOR_TEST_GGUF names no .gguf; set it to run this", path != null)
        val ask = """{"messages":[{"role":"user","content":"What is the capital of France? ${"Think of the map of Europe. ".repeat(20)}"}],"temperature":0,"max_tokens":24}"""
        val gguf = File(path!!)
        fun InteractionModel.says(key: String) = (getStatus() as Map<*, *>)[key]
        val expected = vektor.initModelOptimized(gguf).use { assertEquals(false, it.says("bounded")); it.answer(ask) }
        Engine.with(Engine(threads = 1)) { vektor.initModelOptimized(gguf) }.use { assertEquals(1, it.says("threads")) }
        vektor.initModelBounded(gguf).use { model ->
            assertEquals(expected, model.answer(ask))
            assertEquals(true, model.says("bounded"))
            assertTrue((model.says("threads") as Int) >= 1)
            assertTrue(ModelSessions.all.any { it.name.endsWith("(executorch, bounded)") })
            assertSame(model, vektor.initModelBounded(gguf))
        }
        vektor.openModelBounded(gguf).use { assertEquals(expected, it.answer(ask)) }
        val home = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, GgufPrograms.find(path)!!.name)
        assertEquals(1, packedIn(home).size)
    }
}
