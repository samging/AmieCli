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

/** What choosing something at the interface does */
sealed interface Act {
    /** Goes to the interpreter and runs [line] there as typed; its bare prompt when null */
    data class Type(val line: String?) : Act

    /** Runs the command line `amie [line]` on the plain screen, then comes back */
    data class Command(val line: String) : Act

    /** Closes [what] in the process [pid], this one when null; [name] is how the message calls it */
    data class Close(val pid: Long?, val what: String, val name: String) : Act

    data object Back : Act
}

data class Choice(val label: String, val act: Act, val ink: Ink = Ink.PLAIN)

/**
 * A line of a page. [mark] is the sign before it and its color, [note] what stands dim after the name, [share] a bar
 * from 0 to 1; [details] is what the pane beside the list says of it, and [choices] what Enter or a click offers: one
 * alone is done at once.
 */
data class Item(
    val key: String,
    val text: String,
    val note: String = "",
    val mark: Pair<String, Ink> = " " to Ink.PLAIN,
    val share: Double? = null,
    val indent: Int = 0,
    val details: List<Pair<String, String>> = emptyList(),
    val choices: List<Choice> = emptyList(),
) {
    fun matches(words: String): Boolean = words.lowercase().split(' ').filter { it.isNotEmpty() }
        .all { w -> w in text.lowercase() || w in note.lowercase() || details.any { w in it.second.lowercase() } }
}

/** A page of the interface; [count] stands by its name, green when [live], and [empty] in place of a list with nothing in it */
data class Page(val title: String, val items: List<Item>, val empty: String = "", val count: Int? = null, val live: Boolean = false)

/**
 * The interface: the pages, where the cursor is, what is being typed, and what each [Key] does to them. No terminal in
 * it, so a test can press the keys and read the [Frame]. The mouse is the cursor too: a page's name or a line is
 * chosen by the mouse being over it, and a click is Enter.
 *
 * Letters are always text for the interpreter, never shortcuts, so a line can be typed here as at the prompt; one that
 * starts with a single `/` narrows the page's list instead.
 */
class Home(pages: List<Page>, private val about: () -> List<String> = { emptyList() }, private val close: (Act.Close) -> Unit = {}) {
    var pages: List<Page> = pages
        set(value) {
            // The cursor stays on its line while the lines around it come and go
            val on = selected?.key
            field = value
            on?.let { key -> items.indexOfFirst { it.key == key }.takeIf { it >= 0 }?.let { cursor = it } }
            cursor = cursor.coerceIn(0, (items.size - 1).coerceAtLeast(0))
        }

    var page = 0
        private set
    var cursor = 0
        private set
    var typed = ""
        private set
    /** The line of news at the bottom, until the next key */
    var said = ""

    private class Menu(val item: Item, val openedAt: Long, var cursor: Int = 0)
    private var menu: Menu? = null
    private var top = 0
    private var bodyRows = 10
    private var leaving = false

    private sealed interface Spot {
        data class OnPage(val index: Int) : Spot
        data class OnItem(val index: Int) : Spot
        /** A choice of the menu */
        data class OnChoice(val index: Int) : Spot
        /** The same choice where the pane beside the list names it */
        data class OnOffer(val index: Int) : Spot
    }
    private class Area(val x: IntRange, val y: Int, val spot: Spot)
    private var areas = listOf<Area>()

    val choosing: Boolean get() = menu != null
    private val filter: String? get() = typed.takeIf { it.startsWith("/") && !it.startsWith("//") && !it.startsWith("/*") }?.drop(1)?.trim()
    val items: List<Item> get() = pages[page].items.let { all -> filter?.let { f -> all.filter { it.matches(f) } } ?: all }
    val selected: Item? get() = items.getOrNull(cursor)

    /** What [key] does; not null when it leaves the interface: what to do then, or [Act.Back] to leave amie */
    fun press(key: Key, now: Long = System.currentTimeMillis()): Act? {
        val wasLeaving = leaving
        if (key !is Key.Moved) { said = ""; leaving = false }
        if (key == Key.Named.END_OF_INPUT) return Act.Back
        if (key == Key.Named.INTERRUPT) {
            when {
                menu != null -> menu = null
                typed.isNotEmpty() -> type("")
                wasLeaving -> return Act.Back
                else -> { leaving = true; said = "Ctrl-C again leaves amie, and closes what is open here" }
            }
            return null
        }
        val open = menu
        return if (open != null) pressMenu(open, key, now) else pressPage(key, now)
    }

    private fun pressMenu(open: Menu, key: Key, now: Long): Act? {
        val choices = open.item.choices
        when (key) {
            Key.Named.UP, Key.Named.BACK_TAB -> open.cursor = (open.cursor - 1 + choices.size) % choices.size
            Key.Named.DOWN, Key.Named.TAB -> open.cursor = (open.cursor + 1) % choices.size
            Key.Named.ESCAPE, Key.Named.LEFT -> menu = null
            Key.Named.ENTER -> return choose(choices[open.cursor])
            is Key.Moved -> (spotAt(key.x, key.y) as? Spot.OnChoice)?.let { open.cursor = it.index }
            // The second click of a double click lands on whatever the menu put under the mouse
            is Key.Clicked -> if (now - open.openedAt > DOUBLE_CLICK_MS) {
                val spot = spotAt(key.x, key.y) as? Spot.OnChoice
                if (spot == null) menu = null else return choose(choices[spot.index])
            }
            else -> {}
        }
        return null
    }

    private fun pressPage(key: Key, now: Long): Act? {
        when (key) {
            Key.Named.LEFT, Key.Named.BACK_TAB -> turnTo((page - 1 + pages.size) % pages.size)
            Key.Named.RIGHT, Key.Named.TAB -> turnTo((page + 1) % pages.size)
            Key.Named.UP -> move(-1)
            Key.Named.DOWN -> move(1)
            Key.Named.PAGE_UP -> move(-bodyRows)
            Key.Named.PAGE_DOWN -> move(bodyRows)
            Key.Named.HOME -> move(-items.size)
            Key.Named.END -> move(items.size)
            Key.Named.ESCAPE, Key.Named.CLEAR_LINE -> type("")
            Key.Named.BACKSPACE -> type(typed.dropLast(if (typed.lastOrNull()?.isLowSurrogate() == true) 2 else 1))
            Key.Named.ENTER -> return if (typed.isNotBlank() && filter == null) Act.Type(typed).also { type("") } else enter(now)
            is Key.Text -> type(typed + key.text)
            is Key.Scrolled -> move(key.by)
            is Key.Moved -> when (val spot = spotAt(key.x, key.y)) {
                is Spot.OnPage -> if (spot.index != page) turnTo(spot.index)
                is Spot.OnItem -> cursor = spot.index
                else -> {}
            }
            is Key.Clicked -> when (val spot = spotAt(key.x, key.y)) {
                is Spot.OnPage -> { turnTo(spot.index); if (pages[page].title == INTERPRETER) return Act.Type(null) }
                is Spot.OnItem -> { cursor = spot.index; return enter(now) }
                // What closes something is asked about in the menu first, the rest is done at once
                is Spot.OnOffer -> selected?.let { item ->
                    val choice = item.choices[spot.index]
                    if (choice.act is Act.Close) menu = Menu(item, now, spot.index) else return choose(choice)
                }
                else -> {}
            }
            else -> {}
        }
        return null
    }

    private fun enter(now: Long): Act? {
        val item = selected ?: return null
        if (item.choices.size == 1) return choose(item.choices.single())
        if (item.choices.isNotEmpty()) menu = Menu(item, now)
        return null
    }

    private fun choose(choice: Choice): Act? {
        menu = null
        return when (val act = choice.act) {
            Act.Back -> null
            is Act.Close -> { said = "Closing ${act.name}…"; close(act); null }
            else -> act.also { if (filter != null) type("") }
        }
    }

    private fun type(text: String) {
        val on = selected?.key
        typed = text
        cursor = items.indexOfFirst { it.key == on }.coerceAtLeast(0)
    }

    private fun turnTo(index: Int) {
        if (filter != null) typed = ""
        page = index
        cursor = 0
        top = 0
    }

    private fun move(by: Int) {
        cursor = (cursor + by).coerceIn(0, (items.size - 1).coerceAtLeast(0))
    }

    private fun spotAt(x: Int, y: Int): Spot? = areas.lastOrNull { it.y == y && x in it.x }?.spot

    /** The screen as it is now; where each thing is on it is kept for the mouse */
    fun draw(width: Int, height: Int): Frame {
        val frame = Frame(width, height)
        val spots = mutableListOf<Area>()
        if (width < LEAST_WIDTH || height < LEAST_HEIGHT) {
            frame.put(0, 0, "This window is too small for the interface.")
            frame.put(0, 1, "Type a line for the interpreter, Ctrl-D leaves", Ink.DIM)
            frame.put(0, 2, ">>> $typed", Ink.PURPLE)
            areas = spots
            return frame
        }
        drawTop(frame)
        drawPages(frame, spots)
        val bottom = height - 3
        val split = if (width >= WIDE) width * 11 / 20 else width
        drawList(frame, spots, BODY, bottom, split)
        if (split < width) drawDetails(frame, spots, split, bottom)
        frame.across(bottom, '─', Ink.LINE)
        if (split < width) { frame.put(split, BODY - 1, "┬", Ink.LINE); frame.put(split, bottom, "┴", Ink.LINE) }
        drawBottom(frame, bottom + 1)
        menu?.let { drawMenu(frame, spots, it, narrow = split == width) }
        areas = spots
        return frame
    }

    private fun drawTop(frame: Frame) {
        Banner.LOGO.forEachIndexed { i, line ->
            frame.put(MARGIN, 1 + i, line)
            frame.put(MARGIN + Style.KT.first, 1 + i, line.substring(Style.KT), Ink.PURPLE)
        }
        val left = MARGIN + Banner.LOGO.maxOf { it.length } + 3
        about().take(3).forEachIndexed { i, line ->
            val room = frame.width - MARGIN - left
            // The end of a path says more than its start
            val text = if (line.length > room) "…" + line.takeLast((room - 1).coerceAtLeast(0)) else line
            frame.put(frame.width - MARGIN - text.length, 1 + i, text, if (i == 0) Ink.PLAIN else Ink.DIM)
        }
    }

    private fun drawPages(frame: Frame, spots: MutableList<Area>) {
        frame.across(BODY - 1, '─', Ink.LINE)
        var x = MARGIN
        // A narrow window has room for the names alone
        val wide = 2 * MARGIN + pages.sumOf { it.title.length + 3 + (it.count?.let { n -> "$n".length + 1 } ?: 0) } <= frame.width
        pages.forEachIndexed { i, p ->
            val from = x
            x = frame.put(x, BODY - 2, p.title, if (i == page) Ink.PURPLE else Ink.PLAIN, strong = i == page)
            if (wide) p.count?.let { x = frame.put(x + 1, BODY - 2, "$it", if (p.live && it > 0) Ink.GREEN else Ink.DIM) }
            if (i == page) frame.across(BODY - 1, '━', Ink.PURPLE, from, x)
            for (y in BODY - 2..BODY - 1) spots += Area(from - 1..x, y, Spot.OnPage(i))
            x += if (wide) 3 else 2
        }
    }

    private fun drawList(frame: Frame, spots: MutableList<Area>, from: Int, until: Int, width: Int) {
        val rows = items
        bodyRows = until - from
        if (rows.isEmpty()) {
            wrap(if (filter != null) "Nothing here matches '$filter'" else pages[page].empty, width - 2 * MARGIN - 1).lines()
                .forEachIndexed { i, line -> if (from + 1 + i < until) frame.put(MARGIN, from + 1 + i, line, Ink.DIM) }
            return
        }
        top = top.coerceIn((cursor - bodyRows + 1).coerceAtLeast(0), cursor).coerceAtMost((rows.size - bodyRows).coerceAtLeast(0))
        // The notes line up behind the longest name, unless one is so long that nothing would be left for them
        val names = rows.maxOf { it.indent + it.text.length }.coerceAtMost(width / 2 - 4)
        rows.drop(top).take(bodyRows).forEachIndexed { i, item ->
            val index = top + i
            val y = from + i
            val here = index == cursor
            if (here) frame.put(0, y, "▌", Ink.PURPLE, strong = true)
            val x = MARGIN + item.indent
            frame.put(x, y, item.mark.first, item.mark.second, strong = here)
            frame.put(x + 2, y, item.text, if (here) Ink.PURPLE else Ink.PLAIN, strong = here, until = MARGIN + 2 + names)
            var after = MARGIN + 2 + names + 2
            item.share?.let { after = drawBar(frame, after, y, it) + 2 }
            frame.put(after, y, item.note, Ink.DIM, until = width - 2)
            spots += Area(0 until width, y, Spot.OnItem(index))
        }
        // What is above or below is told at the list's edge
        if (top > 0) frame.put(width - 2, from, "↑", Ink.DIM)
        if (top + bodyRows < rows.size) frame.put(width - 2, until - 1, "↓", Ink.DIM)
    }

    private fun drawBar(frame: Frame, x: Int, y: Int, share: Double): Int {
        val full = (share.coerceIn(0.0, 1.0) * BAR).toInt()
        val at = frame.put(x, y, "━".repeat(full), if (share < 0.6) Ink.GREEN else if (share < 0.85) Ink.YELLOW else Ink.RED)
        return frame.put(at, y, "─".repeat(BAR - full), Ink.LINE)
    }

    private fun drawDetails(frame: Frame, spots: MutableList<Area>, x: Int, until: Int) {
        for (y in BODY until until) frame.put(x, y, "│", Ink.LINE)
        val item = selected ?: return
        var y = BODY
        frame.put(x + 2, y, item.text, Ink.PURPLE, strong = true, until = frame.width - 1)
        y += 2
        val label = (item.details.maxOfOrNull { it.first.length } ?: 0) + 2
        item.details.forEach { (name, value) ->
            wrapped(value, frame.width - x - label - 4).forEachIndexed { i, line ->
                if (y < until) {
                    if (i == 0) frame.put(x + 2, y, name, Ink.DIM)
                    frame.put(x + 2 + label, y, line, until = frame.width - 1)
                }
                y++
            }
        }
        y++
        item.choices.forEachIndexed { i, c ->
            if (c.act == Act.Back || y >= until) return@forEachIndexed
            val end = frame.put(x + 2, y, "› ${c.label}", c.ink.takeIf { it != Ink.PLAIN } ?: Ink.ACCENT)
            spots += Area(x + 1..end, y++, Spot.OnOffer(i))
        }
    }

    private fun drawBottom(frame: Frame, y: Int) {
        if (said.isNotEmpty()) frame.put(MARGIN, y, said, Ink.YELLOW)
        else {
            val x = frame.put(MARGIN, y, if (filter != null) "find " else ">>> ", Ink.PURPLE)
            val text = if (filter != null) typed.drop(1) else typed
            val room = frame.width - x - 2
            val end = frame.put(x, y, if (text.length > room) text.takeLast(room) else text)
            frame.put(end, y, "▏", Ink.PURPLE)
            if (typed.isEmpty()) frame.put(end + 2, y, "type a line for the interpreter, :help or amie …", Ink.DIM)
        }
        frame.put(MARGIN, y + 1, when {
            menu != null -> "↑↓ choose · Enter does it · Esc goes back"
            filter != null -> "↑↓ move · Enter opens · Esc shows all"
            typed.isNotEmpty() -> "Enter runs it in the interpreter · Esc clears it"
            else -> "←→ pages · ↑↓ or mouse move · Enter or click opens · / finds · Ctrl-D leaves"
        }, Ink.DIM)
    }

    private fun drawMenu(frame: Frame, spots: MutableList<Area>, open: Menu, narrow: Boolean) {
        val item = open.item
        val lines = if (narrow) item.details.map { (name, value) -> "$name: $value" } else emptyList()
        val choices = item.choices
        val width = (listOf(item.text.length + 4) + lines.map { it.length + 4 } + choices.map { it.label.length + 8 }).max().coerceIn(30, frame.width - 8)
        val shown = lines.take((frame.height - choices.size - 6).coerceAtLeast(0))
        val height = shown.size + choices.size + (if (shown.isEmpty()) 2 else 3)
        val x = (frame.width - width) / 2
        val y = ((frame.height - height) / 2).coerceAtLeast(0)
        // The page behind takes no clicks while the menu is up
        spots.clear()
        for (row in y until y + height) {
            frame.put(x, row, "│" + " ".repeat(width - 2) + "│", Ink.PURPLE)
        }
        frame.put(x, y, "╭" + "─".repeat(width - 2) + "╮", Ink.PURPLE)
        frame.put(x + 2, y, " ${item.text} ", Ink.PURPLE, strong = true, until = x + width - 2)
        frame.put(x, y + height - 1, "╰" + "─".repeat(width - 2) + "╯", Ink.PURPLE)
        shown.forEachIndexed { i, line -> frame.put(x + 2, y + 1 + i, line, Ink.DIM, until = x + width - 1) }
        choices.forEachIndexed { i, c ->
            val row = y + height - 1 - choices.size + i
            val here = i == open.cursor
            if (here) frame.put(x + 2, row, "▌", Ink.PURPLE, strong = true)
            frame.put(x + 4, row, c.label, c.ink, strong = here, until = x + width - 1)
            spots += Area(x + 1 until x + width - 1, row, Spot.OnChoice(i))
        }
    }

    /** [text] in lines of [room], a word longer than one (a path) broken where the line ends */
    private fun wrapped(text: String, room: Int): List<String> = wrap(text, room.coerceAtLeast(8)).lines().flatMap { it.chunked(room.coerceAtLeast(8)) }.ifEmpty { listOf("") }

    companion object {
        const val INTERPRETER = "Interpreter"
        const val LEAST_WIDTH = 60
        const val LEAST_HEIGHT = 16
        /** From this width on, the pane with the line's details stands beside the list */
        private const val WIDE = 96
        private const val MARGIN = 2
        /** The first row of the list, under the logo, the pages' names and their line */
        private const val BODY = 7
        private const val BAR = 20
        private const val DOUBLE_CLICK_MS = 350L
    }
}
