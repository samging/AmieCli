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

/** What was pressed, or where the mouse went, at the interface; the columns and rows count from 0 */
sealed interface Key {
    /** Text typed, one code point */
    data class Text(val text: String) : Key
    enum class Named : Key { UP, DOWN, LEFT, RIGHT, TAB, BACK_TAB, ENTER, ESCAPE, BACKSPACE, DELETE, HOME, END, PAGE_UP, PAGE_DOWN, INTERRUPT, END_OF_INPUT, CLEAR_LINE, REFRESH }
    data class Moved(val x: Int, val y: Int) : Key
    data class Clicked(val x: Int, val y: Int) : Key
    /** The wheel, [by] -1 up or 1 down */
    data class Scrolled(val by: Int) : Key
    /** A sequence that means nothing here */
    data object Other : Key
}

/**
 * Reads [Key]s from a terminal in raw mode, the mouse in its SGR form (`ESC [ < button ; x ; y M`). [read] gives one
 * character within so many milliseconds, [NOTHING] when none came and -1 at the end of the input.
 */
class KeyReader(private val read: (Long) -> Int) {
    /** The next key, null when none came within [wait] ms */
    fun next(wait: Long): Key? = when (val c = read(wait)) {
        NOTHING -> null
        -1, 4 -> Key.Named.END_OF_INPUT
        3 -> Key.Named.INTERRUPT
        9 -> Key.Named.TAB
        10, 13 -> Key.Named.ENTER
        8, 127 -> Key.Named.BACKSPACE
        18 -> Key.Named.REFRESH
        21 -> Key.Named.CLEAR_LINE
        27 -> escape()
        else -> when {
            c < 32 -> Key.Other
            c.toChar().isHighSurrogate() -> Key.Text("${c.toChar()}${read(SEQUENCE_MS).coerceAtLeast(0).toChar()}")
            else -> Key.Text(c.toChar().toString())
        }
    }

    // Escape alone is told from a sequence by nothing following it at once
    private fun escape(): Key = when (read(SEQUENCE_MS)) {
        NOTHING, -1 -> Key.Named.ESCAPE
        '['.code -> sequence()
        'O'.code -> letter(read(SEQUENCE_MS).toChar())
        else -> Key.Other
    }

    private fun sequence(): Key {
        val parameters = StringBuilder()
        while (parameters.length < LONGEST) {
            val c = read(SEQUENCE_MS)
            if (c < 0) return Key.Other
            if (c !in 0x40..0x7e) { parameters.append(c.toChar()); continue }
            val end = c.toChar()
            return when {
                parameters.startsWith("<") -> mouse(parameters.substring(1).split(';').mapNotNull(String::toIntOrNull), end)
                end == '~' -> when (parameters.toString().substringBefore(';')) {
                    "1", "7" -> Key.Named.HOME
                    "4", "8" -> Key.Named.END
                    "3" -> Key.Named.DELETE
                    "5" -> Key.Named.PAGE_UP
                    "6" -> Key.Named.PAGE_DOWN
                    else -> Key.Other
                }
                else -> letter(end)
            }
        }
        return Key.Other
    }

    private fun letter(c: Char): Key = when (c) {
        'A' -> Key.Named.UP
        'B' -> Key.Named.DOWN
        'C' -> Key.Named.RIGHT
        'D' -> Key.Named.LEFT
        'H' -> Key.Named.HOME
        'F' -> Key.Named.END
        'Z' -> Key.Named.BACK_TAB
        else -> Key.Other
    }

    private fun mouse(at: List<Int>, end: Char): Key {
        val (button, x, y) = at.takeIf { it.size == 3 } ?: return Key.Other
        return when {
            button and 64 != 0 -> when (button and 3) { 0 -> Key.Scrolled(-1); 1 -> Key.Scrolled(1); else -> Key.Other }
            button and 32 != 0 -> Key.Moved(x - 1, y - 1)
            // The button let go, so nothing of the click is still to come when it leaves the interface
            end == 'm' && button and 3 == 0 -> Key.Clicked(x - 1, y - 1)
            else -> Key.Other
        }
    }

    companion object {
        /** What JLine's reader gives when the time is up */
        const val NOTHING = -2
        private const val SEQUENCE_MS = 50L
        private const val LONGEST = 32
    }
}
