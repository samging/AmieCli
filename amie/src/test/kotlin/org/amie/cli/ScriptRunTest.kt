/*
 * amie: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the amie authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.amie.cli

import org.example.project.getDirectory
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.PrintStream
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * One script through the interpreter against the test's own AMP folder (AMIE_AMP_DIR, which the build sets to
 * build/test-amp): its console on standard output, an error on standard error with the script's line, the exit code
 * as python's. The first run loads the Kotlin script compiler, so this takes seconds.
 */
class ScriptRunTest {
    private val out = ByteArrayOutputStream()
    private val err = ByteArrayOutputStream()

    @BeforeTest
    fun headless() {
        assertTrue(System.getenv("AMIE_AMP_DIR")?.contains("test-amp") == true, "the tests run against build/test-amp, never the user's AMP")
        AmpFolder.resolve(null)
        Output.install(verbose = false)
    }

    private fun captured(block: () -> Int): Int {
        val stdout = System.out
        val stderr = System.err
        System.setOut(PrintStream(out, true))
        System.setErr(PrintStream(err, true))
        try {
            return block()
        } finally {
            System.setOut(stdout)
            System.setErr(stderr)
        }
    }

    @Test
    fun `a script that logs finishes with its lines on standard output`() {
        val code = captured { ScriptRun.runCode("log(\"hi from vektor\")\nlog(1 + 1)", env = null, name = "-c") }
        assertEquals(Amie.EXIT_OK, code, err.toString())
        val lines = out.toString().lines()
        assertTrue(lines.contains("hi from vektor"), out.toString())
        assertTrue(lines.contains("2"), out.toString())
        assertTrue(File(getDirectory().toString(), "logs.txt").isFile)
    }

    @Test
    fun `a script that fails says its line on standard error and exits with 1`() {
        val code = captured { ScriptRun.runCode("log(\"first\")\nval x: Int = \"no\"", env = null, name = "-c") }
        assertEquals(Amie.EXIT_ERROR, code)
        assertTrue(err.toString().contains("2"), "the error names the script's line 2: ${err}")
    }

    @Test
    fun `a file is a File with no import, and an old call says its new one`() {
        File(getDirectory().toString(), "read-me.csv").writeText("text,label\na,b\nc,d\n")
        assertEquals(Amie.EXIT_OK, captured { ScriptRun.runCode("log(readFile(File(\"read-me.csv\"))!!.rows.size)", env = null, name = "-c") }, err.toString())
        assertTrue("2" in out.toString().lines(), out.toString())
        assertEquals(1, captured { ScriptRun.runCode("source(\"read-me.csv\")\nreadFile(\"read-me.csv\")", env = null, name = "-c") })
        assertTrue("source is readFile now: readFile(File(" in err.toString(), err.toString())
        assertTrue("a file is given as File(" in err.toString(), err.toString())
    }

    @Test
    fun `what an ort block gives is taken by delegation`() {
        val script = """
            val label by ortClosable("one") { "a label" }
            val lines by ortStatic("kept") { listOf(1, 2) }
            val number by ortLimited("some", 2) { 4 }
            val waited by ortAsync { 5 }
            val vector by ortClosable { floatArrayOf(3f) }
            val any by ortRequired().lazy { 6 to 7 }
            val plain by lazy { 8 }
            fun aModel(): String {   // compiled only
                val model by ortStatic("model") { initMod("no-such") }
                val quick by ortLimited("models", 2) { initModOptim("no-such") }
                return model.predict("a") + quick.predict("b")
            }
            log("${'$'}label ${'$'}{lines.sum() + number + waited + any.first + plain} ${'$'}{vector[0]}")
        """.trimIndent()
        assertEquals(Amie.EXIT_OK, captured { ScriptRun.runCode(script, env = null, name = "-c") }, err.toString())
        assertTrue("warning" !in out.toString() + err, "$out$err")
        assertTrue("a label 26 3.0" in out.toString().lines(), out.toString())
    }

    /** Its text in a file there is another run's too: started together, one of them ran the other's script */
    @Test
    fun `a running script is in no file that other runs share`() {
        val script = """
            val shared = File("${getDirectory().toString().replace('\\', '/')}/pluginDir").walk().filter { it.isFile && "only in this script" in it.readText() }
            log("shared: ${'$'}{shared.map { it.name }.toList()}")
        """.trimIndent()
        assertEquals(Amie.EXIT_OK, captured { ScriptRun.runCode(script, env = null, name = "-c") }, err.toString())
        assertTrue("shared: []" in out.toString().lines(), out.toString())
    }

    @Test
    fun `a file that is not there is said and nothing runs`() {
        val code = captured { ScriptRun.readScript("no-such-file.kts")?.let { 0 } ?: Amie.EXIT_ERROR }
        assertEquals(Amie.EXIT_ERROR, code)
        assertTrue(err.toString().contains("no-such-file.kts"))
    }

    @Test
    fun `main runs a command against the AMP folder`() {
        val code = captured { Amie.main(listOf("env", "list")) }
        assertEquals(Amie.EXIT_OK, code, err.toString())
        assertTrue(out.toString().contains("default"), out.toString())
    }

    @Test
    fun `version and usage`() {
        assertEquals(Amie.EXIT_OK, captured { Amie.main(listOf("--version")) })
        assertTrue(out.toString().startsWith("vektor "), out.toString())
        assertTrue(out.toString().contains("Apache-2.0"))
        assertEquals(Amie.EXIT_USAGE, captured { Amie.main(listOf("--nope")) })
        assertEquals(Amie.EXIT_USAGE, captured { Amie.main(listOf("model")) })
        assertEquals(Amie.EXIT_OK, captured { Amie.main(listOf("model", "--help")) })
    }
}
