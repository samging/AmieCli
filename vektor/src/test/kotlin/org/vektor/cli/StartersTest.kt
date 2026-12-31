/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

import org.example.project.components.terminal.window.controller.modules.SAMPLE_DATA
import org.example.project.components.terminal.window.controller.sandbox.SandboxExamples
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import org.example.project.getDirectory
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.PrintStream
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * The starters against the test's own AMP folder (VEKTOR_AMP_DIR, which the build sets to build/test-amp): seeded into
 * its templates as the app seeds them, found by their titles, listed by group by the examples command.
 */
class StartersTest {
    private val out = ByteArrayOutputStream()
    private val err = ByteArrayOutputStream()

    @BeforeTest
    fun headless() {
        assertTrue(System.getenv("VEKTOR_AMP_DIR")?.contains("test-amp") == true, "the tests run against build/test-amp, never the user's AMP")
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
    fun `the starters are seeded into the templates once, tagged with their group, with the dummy model and the sample csv`() {
        Starters.seed()
        val starters = ScriptTemplates.list().filter { "starter" in it.tags }
        SandboxExamples.all.forEach { ex ->
            assertTrue(starters.any { it.name == ex.title && ex.group.lowercase() in it.tags && it.source == "starter" }, "seeded: ${ex.title}")
        }
        assertTrue(File(ScriptTemplates.dir(), ".seeded").isFile)
        assertTrue(File(getDirectory().toString(), SAMPLE_DATA).isFile, "the sample csv the Models starters train on")
        assertTrue(File(getDirectory().toString(), "models/intents/dummy/module.json").isFile, "the dummy model the First steps ask")
        Starters.seed()
        assertEquals(starters.size, ScriptTemplates.list().count { "starter" in it.tags }, "seeding again brings nothing twice")
    }

    @Test
    fun `a starter is found by its title with the case apart, as a starter and as its template`() {
        assertEquals("Ask the dummy model", Starters.find("ask the DUMMY model")?.title)
        assertEquals("Ask the dummy model", Starters.template("ask the dummy model")?.name)
        assertEquals(null, Starters.find("No such starter"))
        val template = assertNotNull(Starters.template("Hello: log at every level"))
        assertEquals(ScriptTemplates.code(template.id), ScriptRun.readScript("Hello: log at every level"), "run by title reads the template's code")
    }

    @Test
    fun `the examples command lists every group and prints a starter by its title`() {
        assertEquals(Vektor.EXIT_OK, captured { Vektor.main(listOf("example")) }, err.toString())
        val listed = out.toString()
        Starters.groups.forEach { assertTrue(listed.lines().contains(it), "group $it listed") }
        assertTrue(listed.contains("  Ask the dummy model"), listed)
        out.reset()
        assertEquals(Vektor.EXIT_OK, captured { Vektor.main(listOf("example", "Ask the dummy model")) }, err.toString())
        assertTrue(out.toString().contains("initModel(\"dummy\")"), out.toString())
        assertEquals(Vektor.EXIT_ERROR, captured { Vektor.main(listOf("example", "No such starter")) })
    }

    @Test
    fun `the command line takes a title after run`() {
        val parsed = CommandLine.parse(listOf("run", "Ask the dummy model"))
        assertEquals(Invocation.Script("Ask the dummy model", emptyList(), interactive = false, options = Options()), parsed)
        assertEquals(Invocation.Command("example", listOf("Ask the dummy model"), Options()), CommandLine.parse(listOf("example", "Ask the dummy model")))
    }
}
