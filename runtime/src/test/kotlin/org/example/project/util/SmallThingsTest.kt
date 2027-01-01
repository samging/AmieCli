package org.example.project.util

import org.example.project.components.terminal.window.controller.script.consoleText
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import ai.onnxruntime.OnnxJavaType
import org.example.project.VektorBuild
import org.example.project.getDirectory
import org.example.project.settings.*
import org.example.project.components.terminal.window.controller.modelLoaders.bert.*
import vektor.*
import org.example.project.components.terminal.window.controller.modelLoaders.aoti.FloatTensor
import org.example.project.components.terminal.window.controller.runtime.SessionRuns
import org.example.project.components.terminal.window.controller.util.*
import java.io.File
import java.nio.file.Files
import kotlin.test.*

class SmallThingsTest {
    private val dir = Files.createTempDirectory("small").toFile()
    @AfterTest fun clean() { dir.deleteTree() }

    private val windows = System.getProperty("os.name").startsWith("Windows")

    @Test
    fun `every kind of tensor reads as floats and as longs`() {
        val shape = longArrayOf(2)
        val same = listOf(floatArrayOf(1f, 0f) to OnnxJavaType.FLOAT, floatArrayOf(1f, 0f) to OnnxJavaType.FLOAT16, floatArrayOf(1f, 0f) to OnnxJavaType.BFLOAT16, longArrayOf(1, 0) to OnnxJavaType.INT64,
            intArrayOf(1, 0) to OnnxJavaType.INT32, doubleArrayOf(1.0, 0.0) to OnnxJavaType.DOUBLE, byteArrayOf(1, 0) to OnnxJavaType.INT8, byteArrayOf(1, 0) to OnnxJavaType.UINT8, booleanArrayOf(true, false) to OnnxJavaType.BOOL)
        same.forEach { (data, type) ->
            val t = OrtFeeds.tensor(data, shape, type)
            // The copy a run's answer is handed over as outlives what it was copied from
            val copy = t.use { it.copy() }
            assertFailsWith<IllegalStateException> { t.floats() }
            assertEquals(type, copy.info.type)
            assertEquals(listOf(2L), copy.shape)
            assertEquals(2, copy.count)
            assertEquals(listOf(1f, 0f), copy.floats().toList(), "$type")
            assertEquals(listOf(1L, 0L), copy.longs().toList(), "$type")
        }
        val words = textTensor(listOf("a", "b"), longArrayOf(1, 2)).use { it.copy() }
        assertEquals("string [1, 2]: a, b", words.line())
        assertFailsWith<IllegalStateException> { words.floats() }
        assertEquals("x int64 [?]", TensorSpec("x", null, "int64").toString())
        assertEquals("one", (textTensor(listOf("one"), longArrayOf()).array() as Array<*>).single())
        assertTrue(tensorOf(FloatArray(12)).line().endsWith(" …"))
        assertEquals(listOf(listOf(1L, 3L), listOf(3L, 1L), listOf(1L, 0L, 4L)), listOf(tensorOf(FloatArray(3)), tensorOf(FloatArray(3), 3, 1), tensorOf(FloatArray(0), 1, 0, 4)).map { it.shape })
        assertEquals(listOf("int64", "int32", "float64"), listOf(tensorOf(longArrayOf(1)), tensorOf(intArrayOf(1)), tensorOf(doubleArrayOf(1.0))).map { it.typeName })
    }

    @Test
    fun `what is read of a tensor is a copy, and the console shows its values`() {
        val values = floatArrayOf(1f, 2f)
        val t = tensorOf(values, 2)
        values[0] = 9f
        t.floats()[1] = 9f
        assertEquals(listOf(1f, 2f), t.floats().toList())
        assertEquals("scores: float32 [2]: 1.0, 2.0", consoleText(mapOf("scores" to t)))
        t.close()
        assertTrue(consoleText(t).endsWith(", closed"))
    }

    @Test
    fun `the open sizes of a shape are filled by the count of values`() {
        assertEquals(listOf(1L, 5L), OrtFeeds.shapeFor(null, 5))
        assertEquals(listOf(1L, 3L, 4L), OrtFeeds.shapeFor(listOf(-1, 3, -1), 12))
        assertEquals(listOf(2L, 3L), OrtFeeds.shapeFor(listOf(2, 3), 6))
        assertEquals(emptyList(), OrtFeeds.shapeFor(emptyList(), 1))
        assertFailsWith<IllegalArgumentException> { OrtFeeds.shapeFor(emptyList(), 2) }
        assertFailsWith<IllegalArgumentException> { OrtFeeds.shapeFor(listOf(2, 3), 5) }
        assertFailsWith<IllegalArgumentException> { OrtFeeds.shapeFor(listOf(-1, 3), 5) }
    }

    @Test
    fun `a native tensor is given back once and refuses to be read after it`() {
        val t = FloatTensor.of(floatArrayOf(1f, 2f, 3f, 4f), 2, 2)
        assertEquals(4, t.numel)
        t[3] = 9f
        assertEquals(9f, t[3])
        assertFailsWith<IllegalArgumentException> { t.copyFrom(FloatArray(3)) }
        assertFailsWith<IndexOutOfBoundsException> { t[4] }
        t.close()
        t.close()
        listOf<() -> Unit>({ t.toFloatArray() }, { t[0] }, { t[0] = 1f }, { t.copyFrom(FloatArray(4)) }).forEach { assertFailsWith<IllegalStateException> { it() } }
    }

    @Test
    fun `the runs a model's log holds are read, and a line of another kind is not one`() {
        assertEquals(emptyList(), SessionRuns.read(dir))
        assertFalse(SessionRuns.asked(dir))
        assertEquals(0, SessionRuns.incoming(dir))
        SessionRuns.logFile(dir).writeText("""
            12:00:00 #3 opened
            12:00:01 #3 run "turn it on" -> on:0.9, off:0.1 +2 (12 ms)
            12:00:02 #3 run "say \"hi\"" -> plain answer (3 ms)
            12:00:03 #3 run "a: b" -> x:y:0.5, z:none (4 ms)
        """.trimIndent())
        val runs = SessionRuns.read(dir)
        assertEquals(listOf("on", null, "x:y"), runs.map { it.top })
        assertEquals(listOf(12, 3, 4), runs.map { it.millis })
        assertEquals("turn it on", runs[0].text)
        assertEquals(1, SessionRuns.read(dir, limit = 1).size)
        assertTrue(SessionRuns.asked(dir))
        SessionRuns.incomingFile(dir).writeText("{}\n\n{}\n")
        assertEquals(2, SessionRuns.incoming(dir))
    }

    @Test
    fun `secrets are read from a file, quoted, exported or commented out`() {
        val file = File(dir, "secrets.env").apply { writeText("# note\nexport VEKTOR_T_A=\"one two\"\nVEKTOR_T_B='x=y'\nVEKTOR_T_EMPTY=\nnothing\n =lost\n") }
        assertEquals(mapOf("VEKTOR_T_A" to "one two", "VEKTOR_T_B" to "x=y"), Secrets.parse(file.readText()))
        Secrets.load(file)
        Secrets.load(File(dir, "gone"))
        assertEquals("x=y", Secrets.resolve("\$ENV:VEKTOR_T_B"))
        assertEquals("", Secrets.resolve("\$ENV:VEKTOR_T_NONE"))
        assertEquals("plain", Secrets.resolve("plain"))
        Secrets.load(File(dir, "none.env").apply { writeText("") })
        assertNull(Secrets.get("VEKTOR_T_A"))
    }

    @Test
    fun `the settings are kept within their limits, and a damaged file gives the first ones`() {
        val file = File(getDirectory().toString(), "settings.json")
        AppSettings.setUiScale(9f)
        AppSettings.setEditorFontSize(2)
        AppSettings.setConsoleDock(ToolDock.Left)
        AppSettings.setTemplatesDock(ToolDock.Right)
        AppSettings.setAssistantModel("tiny")
        AppSettings.setDockSizes(1f, 2f, 3f)
        AppSettings.setModelsSidebar(false)
        AppSettings.setFirstStepsHidden(true)
        AppSettings.setReindentOnEnter(false)
        AppSettings.setRunDetails(true)
        AppSettings.reload()
        assertEquals(Settings(AppSettings.MAX_SCALE, ToolDock.Left, ToolDock.Right, "tiny", 1f, 2f, 3f, false, true, 11, false, true), AppSettings.current.value)
        file.writeText("""{"uiScale":0.1,"unknown":1}""")
        AppSettings.reload()
        assertEquals(AppSettings.MIN_SCALE, AppSettings.current.value.uiScale)
        file.writeText("{")
        AppSettings.reload()
        assertEquals(Settings(), AppSettings.current.value)
        file.delete()
    }

    @Test
    fun `the process says what memory it holds, and a folder what is in it`() {
        // Windows says nothing of it yet, and a model's files stand in for what it took
        val now = MemoryNow.read()
        if (!windows) assertTrue(now!!.residentBytes > 10L shl 20 && now.heapUsedBytes > 0)
        assertTrue((MemoryNow.footprintOf(ProcessHandle.current().pid()) ?: 1) > 0)
        assertNull(MemoryNow.footprintOf(Int.MAX_VALUE.toLong()))
        File(dir, "a").writeBytes(ByteArray(7)); File(dir, ".hidden").writeBytes(ByteArray(9)); File(dir, "sub").mkdir()
        assertEquals(7, FileSizes.folder(dir))
        assertEquals(0, FileSizes.folder(File(dir, "gone")))
        assertTrue(VektorBuild.version.isNotBlank() && VektorBuild.builtAt != null)
    }
}
