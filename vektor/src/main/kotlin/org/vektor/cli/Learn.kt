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

/** `vektor docs`: the learn book, vektor chapter by chapter from the first line to a model served, as HTML in the browser */
object LearnCommand : Command("docs", "The learn book") {
    override val actions = listOf(
        "docs" to "opens the book in the browser",
        "docs path" to "prints where it is",
    )
    override val defaultAction = "open"

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "open" -> LearnBook.openInBrowser(LearnBook.writeToAmp())
            "path" -> {
                println(LearnBook.writeToAmp())
                Vektor.EXIT_OK
            }
            else -> null
        }
    }
}

/**
 * The book itself: learn/index.html of the module, in the jar as a resource. It is copied to AMP/learn to be opened,
 * and copied again when this build's differs, so an older AMP gets the book of the vektor that runs.
 */
object LearnBook {
    private const val RESOURCE = "/learn/index.html"

    /** The book on disk, AMP/learn/index.html, written from this build's copy */
    fun writeToAmp(): File {
        val text = LearnBook::class.java.getResourceAsStream(RESOURCE)?.use { it.readBytes() }
            ?: throw IllegalStateException("This build has no book: learn/index.html isn't in it")
        val copy = File(AmpFolder.dir, "learn/index.html")
        if (!copy.isFile || !copy.readBytes().contentEquals(text)) {
            copy.parentFile.mkdirs()
            copy.writeBytes(text)
        }
        return copy
    }

    /** Opens [file] with what the OS opens files with: the browser for HTML; when nothing can, says where the book is */
    fun openInBrowser(file: File): Int = openInBrowser(file.path)

    /** Opens [place], a file's path or a URL */
    fun openInBrowser(place: String): Int {
        val os = System.getProperty("os.name").lowercase()
        val command = when {
            "mac" in os -> listOf("open", place)
            "win" in os -> listOf("rundll32", "url.dll,FileProtocolHandler", place)
            else -> listOf("xdg-open", place)
        }
        val opened = runCatching { ProcessBuilder(command).redirectErrorStream(true).start().waitFor() == 0 }.getOrDefault(false)
        if (!opened) System.err.println(Style.error("No browser opened it; it is at $place"))
        return if (opened) Vektor.EXIT_OK else Vektor.EXIT_ERROR
    }
}
