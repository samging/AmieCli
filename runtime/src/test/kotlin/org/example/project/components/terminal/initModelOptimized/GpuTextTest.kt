package org.example.project.components.terminal.initModelOptimized

import org.example.project.components.terminal.conversion.Gguf
import org.example.project.components.terminal.conversion.MlxPrograms
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.junit.Assume.assumeTrue
import org.junit.Test
import vektor.withInterpreter
import java.io.File
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/** initModelOptimized with the GPU asked for: a text model goes to MLX on a Mac with Apple silicon, and anything else says why it stays on the CPU */
class GpuTextTest {
    private fun wanted(gpu: Boolean, bounded: Boolean = false): Pair<Boolean, List<String>> {
        val said = ArrayList<String>()
        return Engine.with(Engine(gpu = gpu)) { MlxPrograms.wanted("m", "initModelOptimized", bounded, said::add) } to said
    }

    @Test
    fun withoutTheGpuAskedForNothingIsSaid() = assertEquals(false to emptyList(), wanted(gpu = false))

    @Test
    fun whereMlxCannotRunItSaysWhyAndTakesTheCpu() {
        val why = MlxPrograms.whyNot()
        val (gpu, said) = wanted(gpu = true)
        assertEquals(why == null, gpu)
        assertEquals(listOfNotNull(why?.let { "initModelOptimized: m runs on the CPU, --gpu or not: $it" }), said)
        if (!System.getProperty("os.name").startsWith("Mac")) assertTrue("Apple silicon" in why.orEmpty(), "$why")
    }

    @Test
    fun aBoundedModelStaysOnTheCpu() {
        val (gpu, said) = wanted(gpu = true, bounded = true)
        assertFalse(gpu)
        assertTrue("bounded" in said.single(), said.single())
    }

    @Test
    fun aModelThatReadsPicturesStaysOnTheCpu() {
        val dir = kotlin.io.path.createTempDirectory("pictures").toFile()
        try {
            listOf("seer-f16.gguf", "mmproj-seer-f16.gguf").forEach { File(dir, it).writeText("") }
            assertTrue("pictures" in assertFailsWith<MlxPrograms.NotOnMlx> { MlxPrograms.of(Gguf("seer", File(dir, "seer-f16.gguf"))) }.why)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun aPromptIsReadInRunsOfTheGpusLength() {
        val runs = ArrayList<Pair<Int, Long>>()
        val decoder = ProgramDecoder(4096, atOnce = ProgramDecoder.GPU_TOKENS_AT_ONCE) { (ids, at) ->
            runs += ids.shape.last().toInt() to at.toLongArray().first()
            listOf(modelrt.runtime.Tensor.of(floatArrayOf(0f, 1f), 1, 1, 2))
        }
        decoder.step(LongArray(1100) { 1 }, 3)
        assertEquals(listOf(512 to 3L, 512 to 515L, 76 to 1027L), runs)
        assertTrue(decoder.stride >= TextModels.promptChunk)
    }

    /** The whole way, with a GGUF of one's own (VEKTOR_TEST_GGUF) and llm2mlx installed: a minute for a small one */
    @Test
    fun aGgufAnswersOnTheGpuOptIn() {
        val path = System.getenv("VEKTOR_TEST_GGUF")?.takeIf { File(it).isFile }
        assumeTrue("VEKTOR_TEST_GGUF names no .gguf; set it to run this", path != null)
        assumeTrue(MlxPrograms.whyNot().orEmpty(), MlxPrograms.whyNot() == null)
        fun ask(what: String) = """{"messages":[{"role":"user","content":"$what"}],"temperature":0,"max_tokens":24}"""
        val questions = listOf("What is the capital of France?", "Write a haiku about rain.", "What is the capital of France?")
        withInterpreter("--gpu") {
            val model = initModelOptimized(File(path!!))
            val status = model.getStatus() as Map<*, *>
            println("status: $status")
            assertEquals("mlx", status["backend"])
            val answers = questions.map { model.inference(ask(it)).single() }
            println("answers: $answers")
            assertTrue("Paris" in answers[0], answers[0])
            assertEquals(answers[0], answers[2], "what was asked between is forgotten")
            assertNotEquals(answers[0], answers[1])
        }
        // Checked now: opened again with nothing converted
        withInterpreter("--gpu") {
            val began = System.nanoTime()
            val model = openModelOptimized(File(path!!))
            assertEquals("mlx", (model.getStatus() as Map<*, *>)["backend"])
            println("opened again in ${(System.nanoTime() - began) / 1_000_000} ms")
            assertTrue("Paris" in model.inference(ask(questions[0])).single())
        }
    }
}
