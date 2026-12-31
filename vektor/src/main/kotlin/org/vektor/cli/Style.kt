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

/**
 * The terminal's colors, as ANSI codes: one accent, Kotlin's purple, for the logo's KT, the prompt and names in lists, grey for
 * hints, and green, yellow and red for states alone; [Ink] has the codes. None when the output isn't a terminal (a pipe, a
 * file), when NO_COLOR is set or on a dumb terminal, so what a script prints stays plain text.
 */
object Style {
    val enabled: Boolean = System.console() != null && System.getenv("NO_COLOR").isNullOrEmpty() && System.getenv("TERM") != "dumb"

    fun accent(text: String): String = paint(text, Ink.ACCENT.code)

    /** Bold, for the name of a section */
    fun strong(text: String): String = paint(text, "1")

    fun error(text: String): String = paint(text, Ink.RED.code)

    fun dim(text: String): String = paint(text, Ink.DIM.code)

    /** Green, for what holds: a check that passes, a file filled in */
    fun ok(text: String): String = paint(text, Ink.GREEN.code)

    /** Yellow, for what is fine but not done: an optional file still its template */
    fun warn(text: String): String = paint(text, Ink.YELLOW.code)

    /** The logo with its KT, columns [KT], in the accent */
    fun logo(lines: List<String>): String = lines.joinToString("\n") { l ->
        l.take(KT.first) + accent(l.drop(KT.first).take(KT.count())) + l.drop(KT.last + 1)
    }

    /** Where the K and the T of [Banner.LOGO] are */
    val KT = 12..23

    private fun paint(
        text: String,
        code: String,
    ): String = if (enabled && text.isNotEmpty()) "\u001b[${code}m$text\u001b[0m" else text
}
