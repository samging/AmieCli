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

    /** Runs the command line `vektor [line]` on the plain screen, then comes back */
    data class Command(val line: String) : Act

    /** Closes [what] in the process [pid], this one when null; [name] is how the message calls it */
    data class Close(val pid: Long?, val what: String, val name: String) : Act

    data object Back : Act
}

data class Choice(val label: String, val act: Act, val ink: Ink = Ink.PLAIN)

/**
 * A line of a page. [mark] is the state's sign before it and its color, [cells] what stands after the name under the
 * page's columns, or [note] dim where the page has none, [share] a bar from 0 to 1, and [section] the heading it is
 * under. Its own screen says its [details] and offers its [choices]; a choice with no details to it is done at once.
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
    val cells: List<String> = emptyList(),
    val section: String = "",
) {
    fun matches(words: String): Boolean = words.lowercase().split(' ').filter { it.isNotEmpty() }
        .all { w -> w in text.lowercase() || w in note.lowercase() || cells.any { w in it.lowercase() } || details.any { w in it.second.lowercase() } }
}

/**
 * A list of the interface. The main menu has it while there is something in it, or when it [stays]; More... has it
 * otherwise. [empty] stands in place of its lines with [starts], the commands that fill it and what each does, and
 * [columns] are the headings over the names and their cells. [live] is what its [count] things are ("open"), said in the status.
 */
data class Page(
    val title: String, val items: List<Item>, val empty: String = "", val count: Int? = null, val live: String? = null,
    val columns: List<String> = emptyList(), val starts: List<Pair<String, String>> = emptyList(), val stays: Boolean = false,
)

/**
 * The interface: a menu, and the screens it leads to one below another, each a status and a list to choose from. What
 * is on them, where the cursor is and what is being typed, and what each [Key] does to them. No terminal in it, so a
 * test can press the keys and read the [Frame]. The mouse is the cursor too, and a click is Enter.
 *
 * Letters are always text for the interpreter, never shortcuts, so a line can be typed here as at the prompt; one that
 * starts with a single `/` narrows the list instead.
 */
class Home(pages: List<Page>, private val about: () -> List<Pair<String, String>> = { emptyList() }, private val close: (Act.Close) -> Unit = {}) {
    var pages: List<Page> = pages
        set(value) {
            field = value
            // What closed meanwhile has no screen any more
            while (here is Screen.One && one(here as Screen.One) == null) leave()
        }

    /** A screen; [on] is the line its cursor is on, by its key, so it stays there while the lines around it come and go */
    private sealed class Screen(val title: String) {
        var on: String? = null
        var at = 0
        var top = 0
        /** When it came up, in the time of [press] */
        var since: Long? = null

        class Main : Screen("vektor")
        class More : Screen("More")
        class Listed(val page: String) : Screen(page)
        class One(val page: String, val key: String, name: String) : Screen(name)
    }

    private val path = mutableListOf<Screen>(Screen.Main())
    private val here: Screen get() = path.last()

    var typed = ""
        private set
    /** The line of news at the bottom, until the next key */
    var said = ""
    private var leaving = false
    private var bodyRows = 10

    private sealed interface Spot {
        data class OnItem(val index: Int) : Spot
        /** A screen above this one, in the line that says where one is */
        data class OnPath(val depth: Int) : Spot
    }
    private class Area(val x: IntRange, val y: Int, val spot: Spot)
    private var areas = listOf<Area>()

    /** The page shown, or the one the thing shown is on */
    val page: String? get() = when (val s = here) { is Screen.Listed -> s.page; is Screen.One -> s.page; else -> null }
    /** Whether what is chosen from is what to do with one thing */
    val choosing: Boolean get() = here is Screen.One
    private val filter: String? get() = typed.takeIf { it.startsWith("/") && !it.startsWith("//") && !it.startsWith("/*") }?.drop(1)?.trim()
    private val all: List<Item> get() = linesOf(here)
    val items: List<Item> get() = all.let { all -> filter?.let { f -> all.filter { it.matches(f) } } ?: all }
    val cursor: Int get() {
        val rows = items
        val found = rows.indexOfFirst { it.key == here.on }
        return if (found >= 0) found else here.at.coerceIn(0, (rows.size - 1).coerceAtLeast(0))
    }
    val selected: Item? get() = items.getOrNull(cursor)

    private fun listed(title: String) = pages.first { it.title == title }
    private fun one(s: Screen.One): Item? = pages.firstOrNull { it.title == s.page }?.items?.firstOrNull { it.key == s.key }
    private fun inMenu(p: Page) = p.title != INTERPRETER && (p.stays || p.items.isNotEmpty())

    private fun linesOf(screen: Screen): List<Item> = when (screen) {
        is Screen.Main -> pages.filter { inMenu(it) && it.title != RESOURCES }.map(::entry) + Item(PROMPT, "Prompt") + Item(MORE, "More...") + Item(EXIT, "Exit")
        is Screen.More -> pages.filter { it.title != INTERPRETER && (!inMenu(it) || it.title == RESOURCES) }.map(::entry) + pages.filter { it.title == INTERPRETER }.flatMap { it.items }
        // With nothing in it, what would fill it is what there is to choose
        is Screen.Listed -> listed(screen.page).let { p -> p.items.ifEmpty { p.starts.map { (command, does) -> Item(START + command, command, does) } } }
        is Screen.One -> one(screen)?.choices.orEmpty().ifEmpty { listOf(Choice("Back", Act.Back)) }.map { Item("$CHOICE${it.label}", it.label, choices = listOf(it)) }
    }

    private fun entry(p: Page) = Item(PAGE + p.title, p.title, p.count?.takeIf { p.live == null && it > 0 }?.toString().orEmpty())

    /** Opens the page [title], as choosing it in the menu does */
    fun open(title: String) {
        if (filter != null) typed = ""
        while (path.size > 1) path.removeLast()
        path += Screen.Listed(title)
    }

    /** What [key] does; not null when it leaves the interface: what to do then, or [Act.Back] to leave vektor */
    fun press(key: Key, now: Long = System.currentTimeMillis()): Act? {
        val wasLeaving = leaving
        if (key !is Key.Moved) { said = ""; leaving = false }
        when (key) {
            Key.Named.END_OF_INPUT -> return Act.Back
            Key.Named.INTERRUPT -> when {
                typed.isNotEmpty() -> type("")
                wasLeaving -> return Act.Back
                else -> { leaving = true; said = "Ctrl-C again to quit" }
            }
            Key.Named.UP, Key.Named.BACK_TAB -> turn(-1)
            Key.Named.DOWN, Key.Named.TAB -> turn(1)
            Key.Named.PAGE_UP -> to(cursor - bodyRows)
            Key.Named.PAGE_DOWN -> to(cursor + bodyRows)
            Key.Named.HOME -> to(0)
            Key.Named.END -> to(items.size)
            Key.Named.ESCAPE -> if (typed.isNotEmpty()) type("") else leave()
            Key.Named.LEFT -> leave()
            // Further in, but nothing is done by it
            Key.Named.RIGHT -> if (!choosing) selected?.takeIf { leads(it) }?.let { return choose(it, now) }
            Key.Named.CLEAR_LINE -> type("")
            Key.Named.BACKSPACE -> type(typed.dropLast(if (typed.lastOrNull()?.isLowSurrogate() == true) 2 else 1))
            Key.Named.ENTER -> return if (typed.isNotBlank() && filter == null) Act.Type(typed).also { type("") } else selected?.let { choose(it, now) }
            is Key.Text -> type(typed + key.text)
            is Key.Scrolled -> to(cursor + key.by)
            is Key.Moved -> (spotAt(key.x, key.y) as? Spot.OnItem)?.let { to(it.index) }
            is Key.Clicked -> when (val spot = spotAt(key.x, key.y)) {
                is Spot.OnPath -> while (path.size > spot.depth + 1) leave()
                // The second click of a double click lands on whatever the first one put under the mouse
                is Spot.OnItem -> if (here.since.let { it == null || now - it > DOUBLE_CLICK_MS }) { to(spot.index); return selected?.let { choose(it, now) } }
                null -> {}
            }
            else -> {}
        }
        return null
    }

    /** Whether choosing [item] shows another screen, and does nothing yet */
    private fun leads(item: Item): Boolean = item.key.startsWith(PAGE) || item.key == MORE || item.details.isNotEmpty() || item.choices.size > 1

    private fun choose(item: Item, now: Long): Act? = when {
        item.key == EXIT -> Act.Back
        item.key == PROMPT -> Act.Type(null)
        item.key == MORE -> enter(Screen.More(), now)
        item.key.startsWith(PAGE) -> enter(Screen.Listed(item.text), now)
        item.key.startsWith(START) -> { type(item.text); null }
        leads(item) -> enter(Screen.One(page.orEmpty(), item.key, item.text), now)
        else -> item.choices.singleOrNull()?.let(::act)
    }

    private fun act(choice: Choice): Act? = when (val act = choice.act) {
        Act.Back -> { leave(); null }
        is Act.Close -> { said = "Closing ${act.name}…"; close(act); leave(); null }
        else -> act.also { if (filter != null) type("") }
    }

    private fun enter(screen: Screen, now: Long): Act? {
        if (filter != null) type("")
        path += screen.also { it.since = now }
        return null
    }

    private fun leave() {
        if (filter != null) type("")
        if (path.size > 1) path.removeLast()
    }

    private fun type(text: String) {
        val on = selected?.key
        typed = text
        to(items.indexOfFirst { it.key == on }.coerceAtLeast(0))
    }

    /** To the line [index], or the nearest there is */
    private fun to(index: Int) {
        val rows = items
        here.at = index.coerceIn(0, (rows.size - 1).coerceAtLeast(0))
        here.on = rows.getOrNull(here.at)?.key
    }

    /** One line up or down; a short menu goes round */
    private fun turn(by: Int) {
        val n = items.size
        if (n > 0) to(if (here is Screen.Listed) cursor + by else (cursor + by + n) % n)
    }

    private fun spotAt(x: Int, y: Int): Spot? = areas.lastOrNull { it.y == y && x in it.x }?.spot

    /** The screen as it is now; where each thing is on it is kept for the mouse */
    fun draw(width: Int, height: Int): Frame {
        val frame = Frame(width, height)
        val spots = mutableListOf<Area>()
        if (width < LEAST_WIDTH || height < LEAST_HEIGHT) {
            frame.put(0, 0, "Window too small")
            frame.put(0, 1, ">>> $typed", Ink.ACCENT)
            areas = spots
            return frame
        }
        val until = height - 3
        var y = if (here is Screen.Main && height >= TALL) drawLogo(frame) else drawPath(frame, spots)
        // The status gives way where the list needs the rows
        val room = until - y - 1 - lines(items).size.coerceAtMost(LEAST_ROWS)
        y = drawStatus(frame, y, y + room.coerceAtLeast(0))
        drawList(frame, spots, y, until)
        drawBottom(frame, height - 2)
        areas = spots
        return frame
    }

    private fun drawLogo(frame: Frame): Int {
        Banner.LOGO.forEachIndexed { i, line ->
            frame.put(MARGIN, 1 + i, line)
            frame.put(MARGIN + Style.KT.first, 1 + i, line.substring(Style.KT), Ink.ACCENT)
        }
        return 1 + Banner.LOGO.size + 1
    }

    /** Where one is: the screens above this one, each to click on, and how much is listed */
    private fun drawPath(frame: Frame, spots: MutableList<Area>): Int {
        var x = MARGIN
        path.forEachIndexed { i, s ->
            val last = i == path.lastIndex
            val end = frame.put(x, 1, s.title, if (last) Ink.PLAIN else Ink.DIM, strong = last, until = frame.width - MARGIN)
            spots += Area(x until end, 1, Spot.OnPath(i))
            x = if (last) end else frame.put(end, 1, " › ", Ink.LINE)
        }
        if (here is Screen.Listed) listed((here as Screen.Listed).page).items.size.takeIf { it > 0 }?.let { n ->
            frame.put(x + 2, 1, if (filter != null) "${items.size} of $n" else "$n", Ink.DIM)
        }
        return 3
    }

    /** What holds now, a label and its value on each row; the first free row after it */
    private fun drawStatus(frame: Frame, from: Int, until: Int): Int {
        val rows: List<Triple<Boolean?, String, String>> = when (val s = here) {
            is Screen.Main -> pages.filter { it.live != null }.map { p -> Triple((p.count ?: 0) > 0, p.title, if ((p.count ?: 0) > 0) "${p.count} ${p.live}" else "none") } +
                about().map { (name, value) -> Triple(true, name, value) }
            is Screen.One -> one(s)?.details.orEmpty().map { (name, value) -> Triple(null, name, value) }
            is Screen.Listed -> { if (listed(s.page).items.isEmpty() && filter == null) { frame.put(MARGIN, from, listed(s.page).empty); return from + 2 } else return from }
            is Screen.More -> return from
        }
        if (rows.isEmpty()) return from
        val left = if (rows.any { it.first != null }) MARGIN + 2 else MARGIN
        val label = rows.maxOf { it.second.length } + 3
        var y = from
        rows.forEach { (on, name, value) ->
            wrapped(value, frame.width - left - label - MARGIN).forEachIndexed { i, line ->
                if (y >= until) return@forEach
                if (i == 0) {
                    on?.let { frame.put(MARGIN, y, if (it) ON else OFF, if (it) Ink.ACCENT else Ink.LINE) }
                    frame.put(left, y, name, Ink.DIM)
                }
                frame.put(left + label, y++, line, if (on == false) Ink.DIM else inkOf(line).takeIf { it != Ink.DIM } ?: Ink.PLAIN)
            }
        }
        return y + 1
    }

    /** The rows a list takes: its items by their number, with a heading (null: an empty row) where a section begins */
    private fun lines(rows: List<Item>): List<Pair<Int?, String?>> = rows.flatMapIndexed { i, item ->
        val begins = item.section.isNotEmpty() && item.section != rows.getOrNull(i - 1)?.section
        (if (begins) listOfNotNull((null to null).takeIf { i > 0 }, null to item.section) else emptyList()) + (i to null)
    }

    private fun drawList(frame: Frame, spots: MutableList<Area>, start: Int, until: Int) {
        val rows = items
        if (rows.isEmpty()) { filter?.let { frame.put(MARGIN, start, "No match") }; return }
        val on = cursor
        val width = frame.width - MARGIN
        // A sign before the names only where a line has one
        val first = MARGIN + 2 + if (rows.any { it.mark.first.isNotBlank() }) 2 else 0
        val columns = (here as? Screen.Listed)?.let { listed(it.page).columns }.orEmpty().takeIf { it.isNotEmpty() && rows.any { r -> r.cells.isNotEmpty() } }
        val from = if (columns != null) start + 1 else start
        bodyRows = (until - from).coerceAtLeast(1)
        val lines = lines(rows)
        val at = lines.indexOfFirst { it.first == on }
        val top = here.top.coerceIn((at - bodyRows + 1).coerceAtLeast(0), if (on == 0) 0 else at).coerceAtMost((lines.size - bodyRows).coerceAtLeast(0))
        here.top = top
        val longest = maxOf(columns?.first()?.length ?: 0, rows.maxOf { it.indent + it.text.length })
        val (names, places) = if (columns != null) columnsOf(columns, rows, longest, width - first) else longest.coerceAtMost((width - first) / if (rows.any { it.note.isNotEmpty() || it.share != null }) 2 else 1) to emptyList()
        columns?.let { titles ->
            frame.put(first, start, titles.first(), Ink.DIM)
            places.forEachIndexed { i, (c, x) -> frame.put(first + x, start, titles[c + 1], Ink.DIM, until = places.getOrNull(i + 1)?.let { first + it.second - 1 } ?: width) }
        }
        lines.drop(top).take(bodyRows).forEachIndexed { i, (index, heading) ->
            val y = from + i
            if (index == null) { heading?.let { frame.put(MARGIN, y, it, Ink.DIM) }; return@forEachIndexed }
            val item = rows[index]
            val chosen = index == on
            if (chosen) frame.put(MARGIN, y, "›", Ink.ACCENT, strong = true)
            frame.put(MARGIN + 2 + item.indent, y, item.mark.first, item.mark.second)
            val ink = item.choices.singleOrNull()?.ink?.takeIf { it == Ink.RED } ?: if (chosen) Ink.ACCENT else Ink.PLAIN
            frame.put(first + item.indent, y, item.text, ink, strong = chosen, until = first + names)
            places.forEachIndexed { n, (c, x) ->
                val cell = item.cells.getOrElse(c) { "" }
                frame.put(first + x, y, cell, inkOf(cell), until = places.getOrNull(n + 1)?.let { first + it.second - 1 } ?: width)
            }
            if (columns == null) {
                var after = first + names + GAP
                item.share?.let { after = drawBar(frame, after, y, it) + 2 }
                frame.put(after, y, item.note, Ink.DIM, until = width)
            }
            spots += Area(0 until frame.width, y, Spot.OnItem(index))
        }
        // What is above or below is told at the list's edge
        if (top > 0) frame.put(frame.width - 1, from, "↑", Ink.ACCENT)
        if (top + bodyRows < lines.size) frame.put(frame.width - 1, until - 1, "↓", Ink.ACCENT)
    }

    /** How wide the names are, and the columns there is room for, each by its number and where it starts: as wide as what is in it, the last ones cut or left out */
    private fun columnsOf(titles: List<String>, rows: List<Item>, longest: Int, room: Int): Pair<Int, List<Pair<Int, Int>>> {
        // One nobody filled takes no room
        val needs = titles.drop(1).mapIndexed { c, title -> c to maxOf(title.length, rows.maxOf { it.cells.getOrElse(c) { "" }.length }) }
            .filter { (c, _) -> rows.any { it.cells.getOrElse(c) { "" }.isNotEmpty() } }.toMutableList()
        // The last column says the least and may be cut; it goes, and then the one before it, where the names would get too little
        fun forNames() = room - needs.withIndex().sumOf { (i, n) -> GAP + if (i == needs.lastIndex) n.second.coerceAtMost(LEAST_LAST) else n.second }
        while (needs.isNotEmpty() && forNames() < longest.coerceAtMost(LEAST_NAME)) needs.removeLast()
        val names = longest.coerceAtMost(forNames())
        var x = names + GAP
        return names to needs.map { (c, wide) -> (c to x).also { x += wide + GAP } }
    }

    /** The color of a state's word; the rest is dim, so the names stand out */
    private fun inkOf(cell: String): Ink = when (cell) {
        "checked", "running", "answering" -> Ink.GREEN
        "failed" -> Ink.RED
        else -> Ink.DIM
    }

    private fun drawBar(frame: Frame, x: Int, y: Int, share: Double): Int {
        val part = share.coerceIn(0.0, 1.0)
        frame.put(x, y, "░".repeat(BAR), Ink.LINE)
        frame.put(x, y, "█".repeat((part * BAR).toInt()), if (part < 0.6) Ink.ACCENT else if (part < 0.85) Ink.YELLOW else Ink.RED)
        return frame.put(x + BAR + 1, y, "${(part * 100).toInt()}%".padStart(4))
    }

    private fun drawBottom(frame: Frame, y: Int) {
        if (said.isNotEmpty()) frame.put(MARGIN, y, said, Ink.YELLOW)
        else {
            val x = frame.put(MARGIN, y, if (filter != null) "find " else ">>> ", Ink.ACCENT, strong = true)
            val text = if (filter != null) typed.drop(1) else typed
            val room = frame.width - x - 2
            val end = frame.put(x, y, if (text.length > room) text.takeLast(room) else text)
            frame.put(end, y, "▏", Ink.ACCENT)
            if (typed.isEmpty()) frame.put(end + 2, y, "Kotlin or :help", Ink.LINE)
        }
        val x = frame.put(MARGIN, y + 1, hints(), Ink.DIM)
        // Which line of a list longer than the screen the cursor is on
        val place = "${cursor + 1} of ${items.size}"
        if (items.size > bodyRows && x + place.length + 2 < frame.width - MARGIN) frame.put(frame.width - MARGIN - place.length, y + 1, place, Ink.DIM)
    }

    private fun hints(): String = when {
        filter != null -> "↑↓ move · Enter select · Esc clear"
        typed.isNotEmpty() -> "Enter run · Esc clear"
        here is Screen.Main -> "↑↓ move · Enter select · ^D quit"
        here is Screen.Listed && items.size > 1 -> "↑↓ move · Enter select · / find · Esc back"
        else -> "↑↓ move · Enter select · Esc back"
    }

    /** [text] in lines of [room]; a path, or a word longer than a line, is broken after a slash where it has one */
    private fun wrapped(text: String, room: Int): List<String> = (if (text.startsWith("/") || text.startsWith("~/")) text else wrap(text, room.coerceAtLeast(8))).lines().flatMap { broken(it, room.coerceAtLeast(8)) }.ifEmpty { listOf("") }

    private fun broken(line: String, room: Int): List<String> {
        val pieces = mutableListOf<String>()
        var rest = line
        while (rest.length > room) {
            val at = (rest.lastIndexOf('/', room - 1) + 1).takeIf { it > room / 3 } ?: room
            pieces += rest.take(at)
            rest = rest.drop(at)
        }
        return pieces + rest
    }

    companion object {
        const val INTERPRETER = "Interpreter"
        const val RESOURCES = "Resources"
        const val LEAST_WIDTH = 60
        const val LEAST_HEIGHT = 16
        /** A status that holds, and one that doesn't */
        const val ON = "⣿"
        const val OFF = "⠶"
        // The keys of the menus' own lines
        private const val PAGE = "page:"
        private const val START = "start:"
        private const val CHOICE = "choice:"
        private const val PROMPT = "menu:prompt"
        private const val MORE = "menu:more"
        private const val EXIT = "menu:exit"
        /** From this height on, the main menu is under the logo */
        private const val TALL = 22
        /** The rows a list gets before the status over it does */
        private const val LEAST_ROWS = 8
        private const val MARGIN = 2
        private const val BAR = 20
        /** Between two columns of a list, the least of the last one, and what the names get before it */
        private const val GAP = 3
        private const val LEAST_LAST = 14
        private const val LEAST_NAME = 24
        private const val DOUBLE_CLICK_MS = 350L
    }
}
