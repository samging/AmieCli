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

import org.jline.utils.WCWidth

/** A color of the interface, as [Style] has them for lines; [code] is its ANSI code */
enum class Ink(val code: String) {
    PLAIN(""), DIM("2"), LINE("38;5;242"), PURPLE("38;5;129"), ACCENT("36"), GREEN("32"), YELLOW("33"), RED("31")
}

/**
 * A screenful of characters, each with its color, drawn at places and then turned into one text. What is drawn past an
 * edge is cut, and a control character in it (a session of another process names itself) is never sent to the terminal.
 */
class Frame(val width: Int, val height: Int) {
    private val chars = IntArray(width * height) { ' '.code }
    private val inks = Array(width * height) { Ink.PLAIN }
    private val bold = BooleanArray(width * height)

    /** Draws [text] from column [x] of row [y], no further than column [until], a cut marked with …; the column after it */
    fun put(x: Int, y: Int, text: String, ink: Ink = Ink.PLAIN, strong: Boolean = false, until: Int = width): Int {
        if (y !in 0 until height) return x
        val end = until.coerceAtMost(width)
        val points = text.codePoints().toArray().filter { WCWidth.wcwidth(it) != 0 }.map { if (WCWidth.wcwidth(it) < 0) '?'.code else it }
        val fits = x + points.sumOf(WCWidth::wcwidth) <= end
        var at = x
        for (c in points) {
            val wide = WCWidth.wcwidth(c)
            if (at + wide > (if (fits) end else end - 1)) break
            set(at, y, c, ink, strong)
            if (wide == 2) set(at + 1, y, REST, ink, strong)
            at += wide
        }
        if (!fits && at in x until end) set(at++, y, '…'.code, ink, strong)
        return at
    }

    /** Row [y] from [from] until [until] in [c] */
    fun across(y: Int, c: Char, ink: Ink, from: Int = 0, until: Int = width) {
        put(from, y, c.toString().repeat((until - from).coerceAtLeast(0)), ink)
    }

    private fun set(x: Int, y: Int, c: Int, ink: Ink, strong: Boolean) {
        if (x !in 0 until width) return
        val i = y * width + x
        chars[i] = c
        inks[i] = ink
        bold[i] = strong
    }

    /** The rows as text, without colors */
    fun plain(): List<String> = (0 until height).map { y -> row(y, codes = false) }

    /** One row with its [codes]; without [colors] (NO_COLOR) what is bold still is, so the cursor shows */
    fun row(y: Int, codes: Boolean = true, colors: Boolean = Style.enabled): String = buildString {
        var now = ""
        for (i in y * width until (y + 1) * width) {
            if (chars[i] == REST) continue
            val code = listOfNotNull("1".takeIf { bold[i] }, inks[i].code.takeIf { colors && it.isNotEmpty() }).joinToString(";")
            if (codes && code != now) {
                append("\u001b[0m")
                if (code.isNotEmpty()) append("\u001b[").append(code).append('m')
                now = code
            }
            appendCodePoint(chars[i])
        }
        if (now.isNotEmpty()) append("\u001b[0m")
    }

    private companion object {
        /** The second column of a wide character */
        const val REST = -1
    }
}
