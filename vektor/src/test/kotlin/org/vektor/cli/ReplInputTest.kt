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
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class ReplInputTest {
    @Test
    fun `a whole line runs`() {
        val input = ReplInput()
        assertEquals(ReplInput.Action.Run("log(\"hi\")"), input.feed("log(\"hi\")"))
        assertFalse(input.continuing)
    }

    @Test
    fun `a blank first line does nothing`() {
        assertEquals(ReplInput.Action.Nothing, ReplInput().feed("   "))
    }

    @Test
    fun `a block waits for its rest and runs once whole`() {
        val input = ReplInput()
        assertEquals(ReplInput.Action.More, input.feed("for (x in 0..3) {"))
        assertTrue(input.continuing)
        assertEquals(ReplInput.Action.More, input.feed("    log(x)"))
        assertEquals(ReplInput.Action.Run("for (x in 0..3) {\n    log(x)\n}"), input.feed("}"))
        assertFalse(input.continuing)
    }

    @Test
    fun `a blank line sends a header whose brackets are closed`() {
        val input = ReplInput()
        assertEquals(ReplInput.Action.More, input.feed("val x = 1 +"))
        assertEquals(ReplInput.Action.More, input.feed("    2 +"))
        assertEquals(ReplInput.Action.Run("val x = 1 +\n    2 +"), input.feed(""))
    }

    @Test
    fun `a blank line inside an open bracket is part of the block`() {
        val input = ReplInput()
        assertEquals(ReplInput.Action.More, input.feed("fun f() {"))
        assertEquals(ReplInput.Action.More, input.feed(""))
        assertEquals(ReplInput.Action.Run("fun f() {\n\n}"), input.feed("}"))
    }

    @Test
    fun `a colon line is a command of the prompt`() {
        assertEquals(ReplInput.Action.Command("help", ""), ReplInput().feed(":help"))
        assertEquals(ReplInput.Action.Command("terminate", "search #3"), ReplInput().feed("  :TERMINATE search #3  "))
    }

    @Test
    fun `help, help(word), quit and exit work without the colon, as python's`() {
        assertEquals(ReplInput.Action.Command("help", ""), ReplInput().feed("help"))
        assertEquals(ReplInput.Action.Command("help", ""), ReplInput().feed("help()"))
        assertEquals(ReplInput.Action.Command("api", "group"), ReplInput().feed("help(group)"))
        assertEquals(ReplInput.Action.Command("api", "vote"), ReplInput().feed("help(\"vote\")"))
        assertEquals(ReplInput.Action.Command("quit", ""), ReplInput().feed("quit()"))
        assertEquals(ReplInput.Action.Command("quit", ""), ReplInput().feed("exit"))
        assertEquals(ReplInput.Action.Run("val helper = 1"), ReplInput().feed("val helper = 1"))
    }

    @Test
    fun `a command line of vektor is run as one, a call on vektor is script`() {
        assertEquals(ReplInput.Action.Command("vektor", "env new prod"), ReplInput().feed("vektor env new prod"))
        assertEquals(ReplInput.Action.Command("vektor", "--help"), ReplInput().feed("  vektor --help "))
        assertEquals(ReplInput.Action.Run("vektor.log(\"x\")"), ReplInput().feed("vektor.log(\"x\")"))
    }

    @Test
    fun `a command needs no vektor before it`() {
        for (line in listOf("session list", "env new prod", "run main.kts --fast", "run ./main.kts", "example \"Serve a model\"", "model list -h", "template save --name shout --path ~/shout.kts", "docs", "session", "sessions list"))
            assertEquals(ReplInput.Action.Command("vektor", line), ReplInput().feed("  $line "), line)
        for (line in listOf("run { 1 }", "run({ 1 })", "group(\"x\").predict(\"hi\")", "template (\"x\")", "model = 1", "sessions.print()", "sessions", "models", "listOf(1)", "nothing list"))
            assertEquals(ReplInput.Action.Run(line), ReplInput().feed(line), line)
    }

    @Test
    fun `a value named as a command is the script's, its actions are still the command's`() {
        val input = ReplInput()
        input.feed("val model = 3; val (group, env) = 1 to 2")
        for (line in listOf("model", "model -1", "model to 3", "model is Int", "group", "env"))
            assertEquals(ReplInput.Action.Run(line), input.feed(line), line)
        assertEquals(ReplInput.Action.Command("vektor", "model list"), input.feed("model list"))
        assertEquals(ReplInput.Action.Command("vektor", "session"), input.feed("session"))
        input.reset()
        assertEquals(ReplInput.Action.Command("vektor", "model"), input.feed("model"))
    }

    @Test
    fun `a command's name inside a block is script`() {
        val input = ReplInput()
        input.feed("val m = listOf(")
        assertEquals(ReplInput.Action.More, input.feed("session list"))
    }

    @Test
    fun `a colon inside a block is script`() {
        val input = ReplInput()
        input.feed("val m = mapOf(")
        assertEquals(ReplInput.Action.Run("val m = mapOf(\n:a to 1)"), input.feed(":a to 1)"))
    }

    @Test
    fun `drop forgets the block`() {
        val input = ReplInput()
        input.feed("if (ok) {")
        input.drop()
        assertFalse(input.continuing)
        assertEquals(ReplInput.Action.Run("log(1)"), input.feed("log(1)"))
    }
}
