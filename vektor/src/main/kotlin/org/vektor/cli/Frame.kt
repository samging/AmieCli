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

import org.jline.utils.WCWidth

/** A color of the interface, as [Style] has them for lines; [code] is its ANSI code */
enum class Ink(val code: String) {
    PLAIN(""), DIM("38;5;245"), LINE("38;5;240"), ACCENT("38;5;99"), GREEN("38;5;71"), YELLOW("38;5;136"), RED("38;5;167")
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
            val code = (listOfNotNull("1".takeIf { bold[i] }) + if (colors) listOf(inks[i].code) else emptyList()).filter { it.isNotEmpty() }.joinToString(";")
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
