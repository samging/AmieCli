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

import java.io.File
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class LearnTest {
    @BeforeTest
    fun headless() {
        assertTrue(System.getenv("VEKTOR_AMP_DIR")?.contains("test-amp") == true, "the tests run against build/test-amp, never the user's AMP")
        AmpFolder.resolve(null)
    }

    @Test
    fun `the book is written to the AMP folder from the build's copy`() {
        val book = LearnBook.writeToAmp()
        assertTrue(book.isFile, book.path)
        assertEquals(File(AmpFolder.dir, "learn/index.html").canonicalPath, book.canonicalPath)
        val text = book.readText()
        assertTrue(text.contains("<title>Learn Vektor</title>"), "the book's title")
        assertTrue(text.contains("id=\"models\""), "the chapter on models")
        // Written again when it changed, so an older AMP gets the book of the vektor that runs
        book.writeText("stale")
        assertEquals(text, LearnBook.writeToAmp().readText())
    }

    @Test
    fun `docs is a command, and path prints where the book is`() {
        assertEquals("docs", Commands.find("docs")?.name)
        assertEquals(null, Commands.find("learn"))
        assertEquals(Invocation.Command("docs", listOf("path"), Options()), CommandLine.parse(listOf("docs", "path")))
    }
}
