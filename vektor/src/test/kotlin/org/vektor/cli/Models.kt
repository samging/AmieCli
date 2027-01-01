package org.vektor.cli

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.modules.deleteModule
import org.example.project.components.terminal.window.controller.modules.moduleExists
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.PrintStream
import kotlin.test.assertTrue

/** What a command printed, and its exit code */
class Printed(val code: Int, val out: String, val err: String)

/** Runs [block] with its standard output and error kept, [input] for its standard input */
fun printed(input: String = "", block: () -> Int): Printed {
    val out = ByteArrayOutputStream()
    val err = ByteArrayOutputStream()
    val before = Triple<InputStream, PrintStream, PrintStream>(System.`in`, System.out, System.err)
    System.setIn(input.byteInputStream()); System.setOut(PrintStream(out, true)); System.setErr(PrintStream(err, true))
    try {
        val code = block()
        return Printed(code, out.toString(), err.toString())
    } finally {
        System.setIn(before.first); System.setOut(before.second); System.setErr(before.third)
    }
}

/** `vektor <line>` as the shell would run it */
fun vektor(line: String, input: String = ""): Printed = printed(input) {
    val command = CommandLine.parse(CommandLine.split(line)) as Invocation.Command
    Commands.find(command.name)!!.run(command.args, command.options)
}

/** The test's own AMP folder (VEKTOR_AMP_DIR, which the build sets to build/test-amp), never the person's */
fun testAmp() {
    assertTrue(System.getenv("VEKTOR_AMP_DIR")?.contains("test-amp") == true, "the tests run against build/test-amp, never the user's AMP")
    AmpFolder.resolve(null)
    Output.install(verbose = false)
}

/** A model of two labels, built in a moment: its encoder tells the two apart by a word */
fun buildSwitch(name: String) {
    if (moduleExists(name)) deleteModule(name)
    val words = listOf("please", "now", "again", "the lamp", "in here", "at once", "for me", "tonight")
    val rows = listOf("on", "off").flatMap { l -> words.map { LabeledText("switch $l $it", l) } }
    val embedder = Embedder { texts, _ -> texts.map { t -> FloatArray(4) { i -> if (i < 2 && listOf("on", "off")[i] in t.split(" ")) 1f else (t.hashCode() shr i and 7) / 100f } } }
    assertTrue(buildClassifier(rows, name, encoder = "switch", dataName = "switch.csv", options = BuildOptions(candidates = listOf(Architecture(hidden = emptyList(), epochs = 40))), embedder = embedder)!!.isFile)
}
