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

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

class CommandLineTest {
    @Test
    fun `a path is shown as the system's shell takes it back`() {
        assertEquals("/a\\ b/c", shownPath("/a b/c", onWindows = false))
        assertEquals("C:\\a\\c", shownPath("C:\\a\\c", onWindows = true))
        assertEquals("\"C:\\a b\\c\"", shownPath("C:\\a b\\c", onWindows = true))
    }

    @Test
    fun `no arguments is the prompt`() {
        assertEquals(Invocation.Repl(Options()), CommandLine.parse(emptyList()))
    }

    @Test
    fun `a file runs as a script with what follows as its arguments`() {
        val parsed = CommandLine.parse(listOf("train.kts", "a", "b"))
        assertEquals(Invocation.Script("train.kts", listOf("a", "b"), interactive = false, Options()), parsed)
    }

    @Test
    fun `run names the file the same way`() {
        assertEquals(Invocation.Script("x.kts", emptyList(), interactive = false, Options()), CommandLine.parse(listOf("run", "x.kts")))
        assertIs<Invocation.Usage>(CommandLine.parse(listOf("run")))
    }

    @Test
    fun `the options come before the script`() {
        val parsed = CommandLine.parse(listOf("-e", "prod", "--amp", "/tmp/amp", "-v", "-q", "-i", "x.kts"))
        assertEquals(Invocation.Script("x.kts", emptyList(), interactive = true, Options(env = "prod", amp = "/tmp/amp", verbose = true, quiet = true)), parsed)
        assertEquals(Options(env = "prod"), CommandLine.parse(listOf("--env=prod")).options)
    }

    @Test
    fun `the engine's options are the command's too`() {
        assertEquals(Options(gpu = true, threads = 4), CommandLine.parse(listOf("--gpu", "--threads", "4")).options)
        assertEquals(Options(threads = 2), CommandLine.parse(listOf("--threads=2", "x.kts")).options)
        for (wrong in listOf(listOf("--threads"), listOf("--threads", "many"), listOf("--threads=0"))) assertIs<Invocation.Usage>(CommandLine.parse(wrong))
        assertEquals(Invocation.Script("x.kts", listOf("--gpu"), interactive = false, Options()), CommandLine.parse(listOf("x.kts", "--gpu")))
    }

    @Test
    fun `-c takes the code`() {
        assertEquals(Invocation.Code("log(1)", interactive = false, Options()), CommandLine.parse(listOf("-c", "log(1)")))
        assertEquals(Invocation.Code("log(1)", interactive = true, Options()), CommandLine.parse(listOf("-i", "-c", "log(1)")))
        assertIs<Invocation.Usage>(CommandLine.parse(listOf("-c")))
    }

    @Test
    fun `a command's name takes its arguments`() {
        assertEquals(Invocation.Command("model", listOf("list"), Options()), CommandLine.parse(listOf("model", "list")))
        assertEquals(Invocation.Command("hf", listOf("search", "bert", "--format", "onnx"), Options()), CommandLine.parse(listOf("hf", "search", "bert", "--format", "onnx")))
    }

    @Test
    fun `help and version`() {
        assertEquals(Invocation.Help(), CommandLine.parse(listOf("-h")))
        assertEquals(Invocation.Help(), CommandLine.parse(listOf("--help")))
        assertEquals(Invocation.Help("model"), CommandLine.parse(listOf("model", "--help")))
        assertEquals(Invocation.Version(), CommandLine.parse(listOf("--version")))
    }

    @Test
    fun `an unknown option is a usage mistake`() {
        val parsed = CommandLine.parse(listOf("--what"))
        assertIs<Invocation.Usage>(parsed)
        assertTrue(parsed.problem.contains("--what"))
        assertIs<Invocation.Usage>(CommandLine.parse(listOf("-e")))
    }

    @Test
    fun `the help is a manual's, commands then options with no titles`() {
        val lines = CommandLine.USAGE.replace(Regex("\u001b\\[[0-9;]*m"), "").lines()
        assertTrue(lines.first().startsWith("usage: vektor "))
        assertTrue(lines.drop(1).all { it.isEmpty() || it.startsWith("  ") }, "no title among them")
        for (c in Commands.all) assertEquals(1, lines.count { it.startsWith("  ${c.name} ") }, c.name)
        for (o in listOf("-c CODE", "-i", "-e, --env NAME", "--amp DIR", "--gpu", "--threads N", "-v, --verbose", "-q, --quiet", "--version", "-h, --help")) assertEquals(1, lines.count { it.startsWith("  $o ") }, o)
    }

    @Test
    fun `every command has help and a summary`() {
        Commands.all.forEach { c ->
            assertTrue(c.help.startsWith("usage: vektor ${c.name}"), c.name)
            assertTrue(c.summary.isNotBlank(), c.name)
            assertTrue(c.actions.isNotEmpty(), c.name)
        }
        assertTrue(CommandLine.USAGE.contains("hf"))
    }

    @Test
    fun `flags read options, values and words`() {
        val flags = Flags(listOf("bert", "--format", "onnx", "--limit=5", "--dry", "more"), valued = setOf("--format", "--limit"), switches = setOf("--dry"))
        assertEquals(listOf("bert", "more"), flags.words)
        assertEquals("onnx", flags.valueOf("--format"))
        assertEquals("5", flags.valueOf("--limit"))
        assertTrue(flags.has("--dry"))
        assertNull(flags.problem)
        assertEquals("Unknown option --other", Flags(listOf("--other=1"), valued = emptySet()).problem)
    }

    @Test
    fun `a text, a number and all after two dashes are words`() {
        val flags = Flags(listOf("-5", "-", "--well, yes", "- a", "--", "--dry", "-x"), valued = emptySet())
        assertNull(flags.problem)
        assertEquals(listOf("-5", "-", "--well, yes", "- a", "--dry", "-x"), flags.words)
    }

    @Test
    fun `a name or a path is quoted for a script`() {
        assertEquals(listOf("group", "open", "weather", "is it raining", "x y", "z"), CommandLine.split("group open  weather \"is it raining\" 'x y' z "))
        assertEquals("\"a b\"", "a b".quoted())
        assertEquals("\"say \\\"hi\\\" \\\$x \\\\\"", "say \"hi\" \$x \\".quoted())
    }
}
