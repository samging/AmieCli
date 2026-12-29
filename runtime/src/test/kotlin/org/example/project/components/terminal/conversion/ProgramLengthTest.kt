package org.example.project.components.terminal.conversion

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import java.io.File
import java.io.RandomAccessFile
import kotlin.io.path.createTempDirectory
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** How long a text model's program is made for: what is asked, what the model was made for and what the machine holds */
class ProgramLengthTest {
    private fun config(text: String) = Json.parseToJsonElement(text).jsonObject

    // Qwen3 8B's
    private val big = config("""{"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}""")
    private val gb = 1L shl 30

    @Test
    fun `without a word it is as long as the memory allows`() {
        assertEquals(294_912, ProgramLength.bytesPerToken(big))
        assertEquals(4096, ProgramLength.of("m", null, big, memory = 16 * gb))
        assertEquals(2048, ProgramLength.of("m", null, big, memory = 8 * gb))
        assertEquals(1024, ProgramLength.of("m", null, big, memory = 1 * gb))
        assertEquals(4096, ProgramLength.of("m", null, config("{}"), memory = 1 * gb))
    }

    @Test
    fun `what is asked is taken up to what the model was made for`() {
        assertEquals(40960, ProgramLength.of("m", 40960, big, memory = 1 * gb))
        assertTrue("up to 40960 tokens" in assertFailsWith<IllegalArgumentException> { ProgramLength.of("m", 40961, big) }.message!!)
        assertEquals(512, ProgramLength.of("m", null, config("""{"max_position_embeddings":512}""")))
        val long = config("""{"max_position_embeddings":131072,"original_max_position_embeddings":2048,"rope_scaling":{"rope_type":"longrope"}}""")
        assertEquals(2048, ProgramLength.of("m", null, long))
    }

    @Test
    fun `a program bigger than the memory is told of`() {
        val dir = createTempDirectory("length").toFile()
        try {
            val pte = File(dir, "m.pte").apply { writeText("x") }
            val data = File(dir, "m.ptd").also { f -> RandomAccessFile(f, "rw").use { it.setLength(5 * gb) } }
            val files = ProgramFiles(pte, listOf(data), 4096)
            assertNull(ProgramLength.tooBig(files, big, memory = 16 * gb))
            assertTrue("this machine has 4.3 GB" in ProgramLength.tooBig(files, big, memory = 4 * gb)!!)
        } finally {
            dir.deleteRecursively()
        }
    }
}
