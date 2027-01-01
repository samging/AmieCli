package org.vektor.cli

import org.slf4j.LoggerFactory
import java.io.File
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.ValueLayout
import java.util.concurrent.TimeUnit
import kotlin.io.path.createTempDirectory
import kotlin.test.*

/** What a native library writes to standard error itself is a line of the log, not one between a script's own */
class NativeOutputTest {
    private fun run(vararg args: String): Triple<String, String, String> {
        val amp = createTempDirectory("native").toFile()
        try {
            val err = File(amp, "err.txt")
            val java = File(System.getProperty("java.home"), "bin/java").path
            val process = ProcessBuilder(listOf(java, "--enable-native-access=ALL-UNNAMED", "-cp", System.getProperty("java.class.path"), WritesNatively::class.java.name, amp.path) + args)
                .redirectError(err).apply { environment().remove("VEKTOR_AMP_DIR") }.start()
            val out = process.inputStream.bufferedReader().readText()
            assertTrue(process.waitFor(60, TimeUnit.SECONDS))
            return Triple(out, err.readText(), File(amp, "logs.txt").readText())
        } finally {
            amp.deleteRecursively()
        }
    }

    @Test
    fun `a native library's line is kept in the log and off the terminal, a script's own error is shown`() {
        if (System.getProperty("os.name").startsWith("Windows")) return
        val (out, err, log) = run()
        assertEquals(listOf("before", "after"), out.trim().lines())
        assertEquals(listOf("the script's own", "a child at the terminal", "and again"), err.trim().lines())
        assertContains(log, "native: 2026-12-27 [E:onnxruntime:, sequential_executor.cc:572] Non-zero status")
        assertContains(log, "a library's logger")
    }

    @Test
    fun `-v shows it as an internal line`() {
        if (System.getProperty("os.name").startsWith("Windows")) return
        assertContains(run("-v").first, "native: 2026-12-27 [E:onnxruntime:, sequential_executor.cc:572] Non-zero status")
    }
}

object WritesNatively {
    @JvmStatic
    fun main(args: Array<String>) {
        Output.install(verbose = "-v" in args, takeNative = true)
        AmpFolder.resolve(args[0])
        println("before")
        native("\u001b[1;31m2026-12-27 [E:onnxruntime:, sequential_executor.cc:572] Non-zero status\u001b[m\n")
        System.err.println("the script's own")
        runAtTerminal(listOf("sh", "-c", "echo a child at the terminal >&2"))
        native("[W:onnxruntime:, graph.cc:1] after the child\n")
        LoggerFactory.getLogger("ai.djl.Something").error("a library's logger")
        System.err.println("and again")
        println("after")
        NativeOutput.release()
        org.example.project.components.terminal.window.controller.script.HeadlessVektor.close()
    }

    private fun native(text: String) = Arena.ofConfined().use { arena ->
        val linker = Linker.nativeLinker()
        val long = ValueLayout.JAVA_LONG
        val write = linker.downcallHandle(linker.defaultLookup().find("write").orElseThrow(), FunctionDescriptor.of(long, ValueLayout.JAVA_INT, ValueLayout.ADDRESS, long))
        val bytes = text.toByteArray()
        write.invokeWithArguments(2, arena.allocateFrom(ValueLayout.JAVA_BYTE, *bytes), bytes.size.toLong())
    }
}
