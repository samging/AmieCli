/*
 * amie: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright (C) 2026 the amie authors
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
 * License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
 * later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
 * warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
 * details. You should have received a copy of the GNU General Public License along with this program. If not, see
 * <https://www.gnu.org/licenses/>.
 */
package org.amie.cli

/**
 * The terminal's colors, as ANSI codes: the KT of the logo and the prompt in purple, one accent for the commands,
 * dim for hints, red for errors. None when the output isn't a terminal (a pipe, a file), when NO_COLOR is set or on a dumb
 * terminal, so what a script prints stays plain text.
 */
object Style {
    val enabled: Boolean = System.console() != null && System.getenv("NO_COLOR").isNullOrEmpty() && System.getenv("TERM") != "dumb"

    fun accent(text: String): String = paint(text, "36")

    fun prompt(text: String): String = paint(text, "38;5;129")

    fun error(text: String): String = paint(text, "31")

    fun dim(text: String): String = paint(text, "2")

    /** Green, for what holds: a check that passes, a file filled in */
    fun ok(text: String): String = paint(text, "32")

    /** Yellow, for what is fine but not done: an optional file still its template */
    fun warn(text: String): String = paint(text, "33")

    /** The logo with its KT, columns [KT], in the prompt's purple */
    fun logo(lines: List<String>): String = lines.joinToString("\n") { l ->
        l.take(KT.first) + prompt(l.drop(KT.first).take(KT.count())) + l.drop(KT.last + 1)
    }

    /** Where the K and the T of [Banner.LOGO] are */
    val KT = 12..23

    private fun paint(
        text: String,
        code: String,
    ): String = if (enabled && text.isNotEmpty()) "\u001b[${code}m$text\u001b[0m" else text
}
