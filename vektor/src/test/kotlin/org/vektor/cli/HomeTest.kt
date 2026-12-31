package org.vektor.cli

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The interface without a terminal: keys pressed at [Home], what it draws and what it asks for */
class HomeTest {
    private val closed = mutableListOf<Act.Close>()
    private fun session(name: String) = Item(name, name, choices = listOf(Choice("Terminate", Act.Close(7, name, name), Ink.RED), Choice("Back", Act.Back)))
    private fun model(name: String) = Item(name, name, choices = listOf(Choice("Open", Act.Type("initModel(\"$name\")")), Choice("Info", Act.Command("model info $name"))))
    private val home = Home(listOf(
        Page("Sessions", listOf(session("one"), session("two"), session("three")), count = 3, live = "open"),
        Page("Models", listOf(model("greetings"), model("lights"))),
        Page(Home.INTERPRETER, listOf(Item("prompt", "prompt", choices = listOf(Choice("prompt", Act.Type(null)))))),
    )) { closed += it }.apply { open("Sessions") }

    private fun press(vararg keys: Key, now: Long = 0): Act? = keys.map { home.press(it, now) }.last()
    private fun type(text: String) = text.forEach { home.press(Key.Text(it.toString())) }

    /** Where [text] is drawn, the last of its places, so a menu over the page is found before the page */
    private fun at(text: String, width: Int = 120): Pair<Int, Int> {
        val rows = home.draw(width, 30).plain()
        val y = rows.indexOfLast { text in it }
        assertTrue(y >= 0, "'$text' is on the screen:\n${rows.joinToString("\n")}")
        return rows[y].indexOf(text) to y
    }
    private fun click(text: String, now: Long): Act? = at(text).let { (x, y) -> home.press(Key.Clicked(x, y), now) }

    @Test
    fun `a session is terminated by choosing it`() {
        press(Key.Named.DOWN, Key.Named.ENTER)
        assertTrue(home.choosing)
        assertNull(press(Key.Named.ENTER))
        assertEquals(listOf(Act.Close(7, "two", "two")), closed)
        assertFalse(home.choosing)
    }

    @Test
    fun `escape and Back close nothing`() {
        press(Key.Named.ENTER, Key.Named.ESCAPE)
        assertFalse(home.choosing)
        press(Key.Named.ENTER, Key.Named.DOWN, Key.Named.ENTER)
        assertFalse(home.choosing)
        assertTrue(closed.isEmpty())
    }

    @Test
    fun `the mouse over a line chooses it, a click on the way here goes back`() {
        at("three").let { (x, y) -> press(Key.Moved(x, y)) }
        assertEquals("three", home.selected?.key)
        click("vektor", 1_000)
        assertNull(home.page)
        click("Models", 2_000)
        assertEquals("Models", home.page)
    }

    @Test
    fun `the menu has what there is something in, and More the rest`() {
        press(Key.Named.LEFT)
        home.pages += Page("Groups", emptyList(), "No groups yet.", starts = listOf("vektor group add" to "make one"))
        assertEquals(listOf("Sessions", "Models", "Prompt", "More...", "Exit"), home.items.map { it.text })
        assertTrue(home.draw(100, 30).plain().any { "Sessions" in it && "3 open" in it })
        press(Key.Named.END, Key.Named.UP, Key.Named.ENTER)
        assertEquals(listOf("Groups", "prompt"), home.items.map { it.text })
        // On an empty page, what fills it is put in the line to finish
        assertNull(press(Key.Named.ENTER, Key.Named.ENTER))
        assertEquals("vektor group add", home.typed)
        assertEquals(Act.Type("vektor group add"), press(Key.Named.ENTER))
        press(Key.Named.ESCAPE, Key.Named.ESCAPE, Key.Named.END)
        assertEquals(Act.Back, press(Key.Named.ENTER))
    }

    @Test
    fun `a screen goes when what it was about does`() {
        press(Key.Named.DOWN, Key.Named.ENTER)
        assertTrue(home.choosing)
        home.pages = listOf(Page("Sessions", listOf(session("one")))) + home.pages.drop(1)
        assertFalse(home.choosing)
        assertEquals("one", home.selected?.key)
    }

    @Test
    fun `a double click opens the menu and terminates nothing`() {
        click("one", 1_000)
        click("Terminate", 1_100)
        assertTrue(home.choosing && closed.isEmpty())
        click("Terminate", 2_000)
        assertEquals("one", closed.single().what)
    }

    @Test
    fun `the right arrow goes in and does nothing, a click does what it says`() {
        press(Key.Named.RIGHT, Key.Named.RIGHT)
        assertTrue(home.choosing && closed.isEmpty())
        home.open("Models")
        press(Key.Named.RIGHT, now = 1_000)
        assertEquals(Act.Command("model info greetings"), click("Info", 3_000))
    }

    @Test
    fun `what is typed goes to the interpreter as it is, letters are no shortcuts`() {
        type("quit // jk")
        assertEquals(Act.Type("quit // jk"), press(Key.Named.ENTER))
        assertEquals("", home.typed)
        type("// a comment")
        assertEquals(Act.Type("// a comment"), press(Key.Named.ENTER))
    }

    @Test
    fun `a slash narrows the list`() {
        home.open("Models")
        type("/lig")
        assertEquals(listOf("lights"), home.items.map { it.key })
        press(Key.Named.ENTER)
        assertEquals(Act.Type("initModel(\"lights\")"), press(Key.Named.ENTER))
        press(Key.Named.LEFT)
        assertEquals(2, home.items.size)
        assertEquals("lights", home.selected?.key)
    }

    @Test
    fun `the cursor stays on its line when the list changes`() {
        press(Key.Named.DOWN)
        home.pages = listOf(Page("Sessions", listOf(session("zero"), session("one"), session("two")))) + home.pages.drop(1)
        assertEquals("two", home.selected?.key)
        home.pages = listOf(Page("Sessions", emptyList(), "Nothing is open.")) + home.pages.drop(1)
        assertNull(home.selected)
        assertNull(press(Key.Named.DOWN, Key.Named.ENTER))
        at("Nothing is open.")
    }

    @Test
    fun `Ctrl-C clears, then asks, then leaves`() {
        type("x")
        assertNull(press(Key.Named.INTERRUPT))
        assertEquals("", home.typed)
        assertNull(press(Key.Named.INTERRUPT))
        assertNull(press(Key.Named.DOWN, Key.Named.INTERRUPT))
        assertEquals(Act.Back, press(Key.Named.INTERRUPT))
        assertEquals(Act.Back, press(Key.Named.END_OF_INPUT))
    }

    @Test
    fun `every size draws, each row as wide as the screen`() {
        for (menu in listOf(false, true)) {
            if (menu) press(Key.Named.ENTER)
            for (width in listOf(20, 60, 95, 96, 200)) for (height in listOf(5, 16, 50)) {
                val rows = home.draw(width, height).plain()
                assertEquals(height, rows.size)
                assertTrue(rows.all { it.length == width }, "$width by $height")
            }
        }
    }

    @Test
    fun `a name can't send the terminal codes, and a wide one takes its two columns`() {
        val frame = Frame(8, 1)
        frame.put(0, 0, "a\u001b[31m")
        assertEquals("a?[31m  ", frame.plain().single())
        val wide = Frame(6, 1)
        wide.put(0, 0, "日本語字")
        assertEquals("日本… ", wide.plain().single())
    }

    private fun keys(text: String): List<Key> {
        val chars = ArrayDeque(text.map { it.code })
        val reader = KeyReader { chars.removeFirstOrNull() ?: KeyReader.NOTHING }
        return generateSequence { reader.next(0) }.toList()
    }

    @Test
    fun `keys and the mouse are read from what a terminal sends`() {
        assertEquals(listOf(Key.Text("a"), Key.Named.UP, Key.Named.DOWN, Key.Named.DELETE, Key.Named.BACK_TAB, Key.Named.ENTER), keys("a\u001b[A\u001bOB\u001b[3~\u001b[Z\r"))
        assertEquals(listOf<Key>(Key.Named.ESCAPE), keys("\u001b"))
        // A button down, let go, the mouse moved, the wheel both ways
        assertEquals(listOf(Key.Other, Key.Clicked(4, 9), Key.Moved(0, 1), Key.Scrolled(-1), Key.Scrolled(1)), keys("\u001b[<0;5;10M\u001b[<0;5;10m\u001b[<35;1;2M\u001b[<64;1;1M\u001b[<65;1;1M"))
        assertEquals(listOf<Key>(Key.Text("😀"), Key.Text("é")), keys("😀é"))
    }
}
