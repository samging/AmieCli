package org.vektor.cli

import org.jline.terminal.Attributes
import org.jline.terminal.Size
import org.jline.terminal.Terminal
import org.jline.terminal.impl.ExternalTerminal
import java.io.ByteArrayOutputStream
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit
import kotlin.test.*

/** The interface on a terminal of streams: what it shows, what its keys do, and the terminal given back */
class HomeScreenTest {
    private val keys = PipedOutputStream()
    private val shown = ByteArrayOutputStream()
    private lateinit var terminal: Terminal
    private lateinit var screen: HomeScreen

    @BeforeTest fun start() {
        testAmp()
        terminal = ExternalTerminal("test", "xterm-256color", PipedInputStream(keys), shown, Charsets.UTF_8)
        terminal.size = Size(120, 40)
        screen = HomeScreen(terminal)
    }

    @AfterTest fun stop() { keys.close(); terminal.close() }

    private fun type(text: String) { keys.write(text.toByteArray()); keys.flush() }
    /** What is on the screen in letters: the escape sequences taken out */
    private val text get() = shown.toString(Charsets.UTF_8).replace(Regex("\u001b\\[[?0-9;]*[A-Za-z]"), "")
    private fun waitFor(part: String) {
        val until = System.nanoTime() + 20_000_000_000
        while (part !in text) { assertTrue(System.nanoTime() < until, "$part was not shown in\n${text.takeLast(4000)}"); Thread.sleep(20) }
    }

    @Test
    fun `it opens on its pages, moves between them and gives the terminal back`() {
        assertTrue(HomeScreen.fits(terminal))
        val before = terminal.attributes.getLocalFlag(Attributes.LocalFlag.ISIG)
        val left = CompletableFuture.supplyAsync { screen.show() }
        for (page in listOf("Sessions", "Serving", "Models", "Prompt", "More...", "Exit")) waitFor(page)
        type("\t"); type("\t"); type("\u0012")
        waitFor("Reading…")
        type("\u0004")
        assertEquals(Act.Back, left.get(20, TimeUnit.SECONDS))
        assertTrue(shown.toString().trimEnd().endsWith("\u001b[?1049l" + Output.CLEAR_BELOW), "the plain screen is back, clean below the cursor")
        assertEquals(before, terminal.attributes.getLocalFlag(Attributes.LocalFlag.ISIG))
        // Shown again it is as it was left
        val again = CompletableFuture.supplyAsync { screen.show() }
        type("\u0004")
        assertEquals(Act.Back, again.get(20, TimeUnit.SECONDS))
    }

    @Test
    fun `a terminal too small for it keeps the prompt`() {
        terminal.size = Size(Home.LEAST_WIDTH - 1, 40)
        assertFalse(HomeScreen.fits(terminal))
        terminal.size = Size(120, Home.LEAST_HEIGHT)
        assertTrue(HomeScreen.fits(terminal))
    }

    @Test
    fun `a key is waited for after a command`() {
        type("x")
        assertEquals(Key.Text("x"), screen.awaitKey())
    }

    @Test
    fun `leaving the prompt leaves the terminal empty`() {
        terminal.writer().print(Banner.greeting()); terminal.flush()
        Repl(Options()).leaveNothing(terminal)
        val end = shown.toString().trimEnd()
        assertTrue(end.endsWith("\u001b[3J"), "what scrolled off is gone")
        assertTrue("\u001b[2J" in end || "\u001b[J" in end, "the screen is cleared")
    }
}
