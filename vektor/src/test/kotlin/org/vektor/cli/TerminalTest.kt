package org.vektor.cli

import org.jline.terminal.Attributes
import org.jline.terminal.Size
import org.jline.terminal.Terminal
import org.jline.terminal.impl.ExternalTerminal
import org.example.project.components.terminal.conversion.GraphViewer
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** What asks at a terminal, with one that is typed into by the test: the picker of a list and the setup of a package */
class TerminalTest {
    private val stem = "asked-${System.nanoTime()}"
    private val pluginDir get() = File(AmpFolder.dir, "pluginDir")

    @BeforeTest fun start() = testAmp()
    @AfterTest fun stop() {
        pluginDir.listFiles { f -> f.name.startsWith(stem) }?.forEach { it.delete() }
        File(pluginDir, "config").listFiles { f -> f.name.startsWith(stem) }?.forEach { it.deleteRecursively() }
    }

    /** [block] at a terminal where [typed] was typed already, and what was drawn there */
    private fun <T> typing(typed: String, width: Int = 60, whenShown: String = "", block: (Terminal) -> T): Pair<T, String> {
        val keys = PipedOutputStream()
        val out = ByteArrayOutputStream()
        val terminal = ExternalTerminal("test", "xterm", PipedInputStream(keys, 4096), out, Charsets.UTF_8)
        terminal.setSize(Size(width, 30))
        // What is typed ahead isn't written back by the terminal itself, only by who reads it
        terminal.echo(false)
        val before = Repl.currentTerminal
        Repl.currentTerminal = terminal
        fun type() { keys.write(typed.toByteArray()); keys.flush() }
        // A question nobody answers ends as a closed terminal does, never as a test that hangs
        val typist = kotlin.concurrent.thread(isDaemon = true) {
            runCatching {
                if (whenShown.isNotEmpty()) { while (whenShown !in out.toString()) Thread.sleep(10); type() }
                Thread.sleep(20_000)
                keys.close()
            }
        }
        try {
            if (whenShown.isEmpty()) type()
            return block(terminal) to out.toString()
        } finally {
            typist.interrupt()
            Repl.currentTerminal = before
            terminal.close()
        }
    }

    private val lines = listOf(Picker.Line.Header("onnx"), Picker.Line.Row(0, "a.onnx"), Picker.Line.Row(1, "b ".repeat(60)), Picker.Line.Header("other"), Picker.Line.Row(5, "c.gguf"))
    private fun pick(typed: String, several: Boolean, taken: Set<Int> = setOf(0)) =
        typing(typed) { t -> val a = Attributes(t.attributes); Picker.pick("Which?", lines, taken, several, { "taken $it" }, listOf("a foot")).also { assertEquals(a.toString(), t.attributes.toString(), "the terminal is as it was") } }

    @Test
    fun `one line is taken with the arrows and Enter, and the ends meet`() {
        assertEquals(setOf(0), pick("\r", several = false).first)
        assertEquals(setOf(1), pick("\u001b[B\r", several = false).first)
        assertEquals(setOf(5), pick("k\r", several = false).first)
        assertEquals(setOf(0), pick("jjj \r", several = false).first)
        val (left, drawn) = pick("q", several = false, taken = setOf(5))
        assertNull(left)
        assertTrue("> [x]  6  c.gguf" in drawn && "a foot" in drawn && drawn.trimEnd().endsWith("\u001b[?25h"), drawn)
        assertNull(typing("") { Picker.pick("Which?", lines.filterIsInstance<Picker.Line.Header>(), emptySet(), false, { "" }) }.first)
    }

    @Test
    fun `several are marked and unmarked with space`() {
        assertEquals(setOf(1, 5), pick(" j j \r", several = true).first)
        assertEquals(emptySet(), pick(" \r", several = true).first)
        assertNull(pick("n", several = true).first)
    }

    class Quiet { fun run(text: String): List<String> = listOf(text); fun close() = Unit }

    private fun add(name: String) {
        val file = File(AmpFolder.dir, name)
        JarOutputStream(file.outputStream()).use { out ->
            val path = Quiet::class.java.name.replace('.', '/') + ".class"
            out.putNextEntry(ZipEntry(path)); out.write(Quiet::class.java.classLoader.getResourceAsStream(path)!!.readBytes()); out.closeEntry()
            out.putNextEntry(ZipEntry("META-INF/vektor/package.json"))
            out.write("""{"name":"Quiet","version":"1","env":[{"name":"VEKTOR_NOT_SET_$$","required":true,"description":"a key"}],
                "config":[{"file":"$stem.properties","required":true,"template":"# where\nplace=\n# the secret\napi_key=\n"},{"file":"cert.json","required":false,"description":"a certificate"}]}""".toByteArray())
            out.closeEntry()
        }
        assertEquals(Vektor.EXIT_OK, vektor("package add '${file.path}'").code)
        file.delete()
    }
    private fun config(name: String, file: String) = File(pluginDir, "config/${name.removeSuffix(".jar")}/$file")

    @Test
    fun `setup asks for each key, takes them from another jar, and Ctrl-C keeps what is there`() {
        val one = "$stem-1.jar"
        val two = "$stem-2.jar"
        add(one); add(two)
        val cert = File(AmpFolder.dir, "$stem-cert.json").apply { writeText("{}") }
        val (first, asked) = typing("here\rs3c\\ret!\r${cert.path}\r") { vektor("package setup $one") }
        assertEquals(Vektor.EXIT_OK, first.code, first.err)
        assertTrue("place=here" in config(one, "$stem.properties").readText() && "api_key=s3c\\\\ret!" in config(one, "$stem.properties").readText(), "typed as it is, a backslash and a ! too")
        assertEquals("{}", config(one, "cert.json").readText())
        assertFalse("s3c" in asked || "s3c" in first.out, "the secret is typed unseen")
        assertTrue("is read from the environment" in first.out)
        // The other jar's values are offered, then each can be kept, changed or emptied
        val (second, _) = typing("y\r-\r\r\r") { vektor("package setup $two") }
        assertTrue("Took 2 values" in second.out, second.out)
        val now = config(two, "$stem.properties").readText()
        assertTrue("place=\n" in now && "api_key=s3c\\\\ret!" in now, now)
        val (left, _) = typing("\u0003", whenShown = "Take them?") { vektor("package setup $two") }
        assertTrue("Left." in left.out, left.out)
        assertEquals(now, config(two, "$stem.properties").readText())
        assertTrue("setup asks at a terminal" in vektor("package setup $two").err)
        cert.delete()
    }

    @Test
    fun `the config files are printed when there is no editor to open them in`() {
        add("$stem-1.jar")
        val shown = vektor("package config $stem-1.jar --edit")
        assertTrue("$stem.properties" in shown.out, shown.out + shown.err)
        assertTrue("required, still its template" in vektor("package config").out)
        assertTrue("not set, required" in vektor("package config $stem-1.jar").out)
        assertNotEquals(Vektor.EXIT_OK, vektor("package config $stem-1.jar --file none.txt").code)
        assertNotEquals(Vektor.EXIT_OK, vektor("package config $stem-1.jar novalue").code)
    }

    @Test
    fun `a graph is shown from the prompt, picked when a model has several`() {
        // Netron is kept outside AMP and is a download: without it here, this has nothing to show
        org.junit.Assume.assumeTrue(File(GraphViewer.home, "index.html").isFile)
        val dir = File(AmpFolder.dir, "graphs-$stem").apply { mkdirs() }
        try {
            listOf("a.onnx", "b.onnx").forEach { File(dir, it).writeBytes(byteArrayOf(8, 8)) }
            val before = GraphViewer.all.size
            val (shown, drawn) = typing("j\r") { vektor("onnx view '${dir.path}' --no-open") }
            assertEquals(Vektor.EXIT_OK, shown.code, shown.err)
            assertTrue("has several graphs" in drawn && "until vektor is left" in shown.out, shown.out)
            assertEquals(File(dir, "b.onnx").canonicalFile, GraphViewer.all.last().model.canonicalFile)
            val (again, _) = typing("") { vektor("onnx view '${File(dir, "b.onnx").path}' --no-open") }
            assertTrue(" is at http://" in again.out, again.out)
            assertEquals(before + 1, GraphViewer.all.size, "the same graph is shown once")
            assertTrue("give one of them" in vektor("onnx view '${dir.path}' --no-open").err)
            assertTrue("No file and no model" in vektor("onnx view no-such-$stem").err)
            assertTrue("shows one model" in vektor("onnx view a b").err && "ending in .onnx" in vektor("onnx merge a b -o x.txt").err && "output=input" in vektor("onnx merge a b -o x.onnx --map a").err)
        } finally {
            GraphViewer.all.filter { stem in it.model.path }.forEach { it.close() }
            dir.deleteRecursively()
        }
    }
}
