package org.example.project.components.terminal.conversion

import vektor.shape
import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.initModel.ModelFixtures
import org.example.project.components.terminal.initModel.ModelFixtures.denseOnnx
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

/** A release zip on a machine that never had the converters: a model converted already runs, and only converting asks for them */
class WithoutConvertersTest {
    private val vektor = ModelFixtures.script()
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
        vektor.initModelOptimized(pte).use { model ->
            assertEquals("executorch", (model as NativeModel).runtime)
            assertEquals(listOf(1L, 5L), model.run(FloatArray(10) { 1f }).values.single().shape)
        }
    }

    @Test
    fun theConvertersAreWhereInstallerGlobalSaysAndItIsReadAgainWhenItChanges() {
        val root = Files.createTempDirectory("converters").toFile().canonicalFile
        val elsewhere = Files.createTempDirectory("elsewhere").toFile().canonicalFile
        listOf("amieconv", "AOTI4onnx", "pt2Topte").forEach { File(root, it).mkdir() }
        ModelConversions.layout = { ConverterLayout.of(root.toPath()) }
        val first = ModelConversions.pipeline
        assertEquals(File(root, "pt2Topte"), first.layout.pteConverter.toFile())
        assertSame(first, ModelConversions.pipeline, "nothing changed")
        File(root, ConverterLayout.INSTALLER).writeText("""{"pt2Topte": {"path": "${elsewhere.invariantSeparatorsPath}"}}""")
        assertEquals(elsewhere, ModelConversions.pipeline.layout.pteConverter.toFile())
        // One that can't be read stops a conversion, and says which file it is, but no model that is converted already
        File(root, ConverterLayout.INSTALLER).writeText("{")
        assertTrue(ConverterLayout.INSTALLER in assertFailsWith<ConversionException> { ModelConversions.pipeline }.message!!)
        ModelConversions.runners
    }

    @Test
    fun convertingStillSaysThatTheConvertersAreMissing() {
        ModelFixtures.importedFolder("without-converters", mapOf("model.onnx" to denseOnnx()))
        val refused = assertFailsWith<Exception> { vektor.convertModel("without-converters", vektor.convert.PTE) }
        assertTrue(generateSequence<Throwable>(refused) { it.cause }.any { "no converters found" in it.message.orEmpty() }, "$refused")
    }
}
