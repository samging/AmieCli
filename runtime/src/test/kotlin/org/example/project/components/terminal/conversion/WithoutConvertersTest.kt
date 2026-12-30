package org.example.project.components.terminal.conversion

import modelrt.convert.ConversionException
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initMod.ModelFixtures
import org.example.project.components.terminal.initMod.ModelFixtures.denseOnnx
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

/** A release zip on a machine that never had the converters: a model converted already runs, and only converting asks for them */
class WithoutConvertersTest {
    private val amie = ModelFixtures.script()
    private val layout = ModelConversions.layout

    @BeforeTest
    fun hide() {
        ModelConversions.layout = { throw ConversionException("no converters found") }
        ModelConversions.reset()
    }

    @AfterTest
    fun back() {
        ModelConversions.layout = layout
        ModelConversions.reset()
    }

    @Test
    fun aConvertedProgramOpensPassesItsCheckAndAnswers() {
        val missing = ModelConversions.runtimeMissing(ModelFile.PTE)
        assumeTrue("ExecuTorch can't run here: $missing", missing == null)
        val program = javaClass.getResource("/small.pte")!!.readBytes()
        val pte = File(ModelFixtures.folders.typeDir(ModelFolders.ModelType.PTD_PTE), "small/small.pte").apply { parentFile.mkdirs(); writeBytes(program) }
        amie.initModOptim(pte.path).use { model ->
            assertEquals("executorch", (model as NativeModel).runtime)
            assertEquals(listOf(1L, 5L), model.run(FloatArray(10) { 1f }).values.single().shape)
        }
    }

    @Test
    fun convertingStillSaysThatTheConvertersAreMissing() {
        ModelFixtures.importedFolder("without-converters", mapOf("model.onnx" to denseOnnx()))
        val refused = assertFailsWith<Exception> { amie.convertMod("without-converters", "pte") }
        assertTrue(generateSequence<Throwable>(refused) { it.cause }.any { "no converters found" in it.message.orEmpty() }, "$refused")
    }
}
