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
 * Rows in columns. At a terminal a line of [titles] stands above them, a column nobody filled is left out, all but the
 * names and the states is quiet, and a row never runs past the window: a column of paths goes first, then the widest
 * ones give way, cut with …. In a pipe or a file
 * it is the plain columns alone, every cell whole, so what a script reads of a list stays the same.
 */
class Table(private val titles: List<String>, private val rows: List<List<String>>) {
    /** The lines of it, fitted to [width] columns when [styled] */
    fun lines(styled: Boolean = Style.enabled, width: Int = terminalWidth()): List<String> {
        if (rows.isEmpty()) return emptyList()
        val all = rows.maxOf { it.size }
        val filled = (0 until all).filter { c -> !styled || rows.any { it.getOrElse(c) { "" }.isNotBlank() } }
        fun needs(c: Int) = maxOf(titles.getOrElse(c) { "" }.length, rows.maxOf { it.getOrElse(c) { "" }.length })
        // The end of a path alone says nothing: where it doesn't fit, the command that shows one row has it
        val columns = if (!styled || filled.sumOf { needs(it) + 2 } <= width) filled else filled.filter { c -> c == 0 || rows.none { isPath(it.getOrElse(c) { "" }) } }
        val body = rows.map { row -> columns.map { row.getOrElse(it) { "" } } }
        if (!styled) return laid(body, columns.indices.map { c -> body.maxOf { it[c].length } }).map { it.joinToString("  ").trimEnd() }
        val head = columns.map { titles.getOrElse(it) { "" } }
        val widths = fitted((body + listOf(head)).let { every -> columns.indices.map { c -> every.maxOf { it[c].length } } }, width - 1)
        return listOf(Style.strong(laid(listOf(head), widths).single().joinToString("  ").trimEnd())) + laid(body, widths).map { row ->
            row.mapIndexed { c, cell -> if (c == 0) cell else mark(cell) }.joinToString("  ").trimEnd()
        }
    }

    fun print() = lines().forEach(::println)

    private fun laid(body: List<List<String>>, widths: List<Int>) = body.map { row ->
        row.mapIndexed { c, cell -> cut(cell, widths[c]).let { if (c == row.lastIndex) it else it.padEnd(widths[c]) } }
    }

    /** [widths] with the widest made narrower until a row fits in [room], none below [LEAST] */
    private fun fitted(widths: List<Int>, room: Int): List<Int> {
        val now = widths.toMutableList()
        while (now.sum() + 2 * (now.size - 1) > room) {
            val widest = now.indices.maxBy { now[it] }
            if (now[widest] <= LEAST) break
            now[widest]--
        }
        return now
    }

    companion object {
        private const val LEAST = 10
        /** The widest name that has its text beside it */
        private const val BESIDE = 30

        /** Names with a few words for each: beside the name, or under it where the name is long. In the terminal's own color, as a manual is */
        fun entries(all: List<Pair<String, String>>, width: Int): String {
            val column = all.map { it.first.length }.filter { it <= BESIDE }.maxOrNull()?.plus(5) ?: 6
            val pad = " ".repeat(column)
            return all.joinToString("\n") { (name, what) ->
                val text = wrap(what.replaceFirstChar(Char::uppercase), width, pad)
                "  $name" + if (name.length <= BESIDE) text.drop(name.length + 2) else "\n" + text
            }
        }

        /** [cell] in [room] columns: the end of a path says more than its start, the start of anything else */
        fun cut(cell: String, room: Int): String = when {
            cell.length <= room -> cell
            room < 2 -> cell.take(room)
            isPath(cell) -> "…" + cell.takeLast(room - 1)
            else -> cell.take(room - 1) + "…"
        }

        private fun isPath(cell: String) = cell.startsWith("/") || cell.startsWith("~/")

        /** The words a list says a state with, in the colors of the interface */
        private fun mark(cell: String): String = when (cell.trim()) {
            "checked", "answering", "running" -> Style.ok(cell)
            "failed" -> Style.error(cell)
            else -> Style.dim(cell)
        }
    }
}

/** [text] with the user's home folder as ~, for a path that is read and not typed back */
fun homely(text: String): String {
    val home = System.getProperty("user.home").orEmpty()
    return if (home.length > 1 && (text == home || text.startsWith(home + java.io.File.separator))) "~" + text.removePrefix(home) else text
}
