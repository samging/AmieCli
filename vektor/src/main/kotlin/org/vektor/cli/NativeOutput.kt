package org.vektor.cli

import org.example.project.components.terminal.window.controller.console.logInternal
import org.slf4j.LoggerFactory
import java.io.InputStream
import java.io.OutputStream
import java.io.PrintStream
import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout
import java.util.logging.Logger

/**
 * What the native libraries write themselves (ONNX Runtime's `[E:onnxruntime…]`, PyTorch's and ExecuTorch's warnings,
 * Core ML's) goes to the process's standard error, past Java and past [Output]. So that it doesn't land between the
 * lines a script prints, file descriptor 2 is moved onto a pipe, as Jupyter's kernel and pytest do it, and each line
 * read back is one of vektor's internal lines: in AMP/logs.txt always, at the terminal with -v. What is written to
 * System.err, a script's own included, still goes to the real standard error. The loggers of the libraries (slf4j,
 * java.util.logging) are kept with the native ones.
 */
internal object NativeOutput {
    private const val STDERR = 2

    /** The real standard error, kept on another descriptor; -1 while nothing is moved */
    @Volatile private var terminal = -1
    private var pipeIn = -1
    private var reader: Thread? = null

    /** Takes standard error over; nothing changes where the C library has no pipe and dup2 (Windows) */
    @Synchronized
    fun install() {
        if (terminal >= 0 || System.getProperty("os.name").startsWith("Windows")) return
        runCatching {
            val (from, to) = Libc.pipe()
            val kept = Libc.dup(STDERR)
            check(kept >= 0) { "no copy of standard error" }
            Libc.dup2(to, STDERR)
            Libc.close(to)
            // Both take System.err as it is when they start, which is the pipe for this one moment
            System.setProperty("org.slf4j.simpleLogger.cacheOutputStream", "true")
            LoggerFactory.getLogger("vektor")
            Logger.getLogger("").handlers
            System.setErr(PrintStream(Descriptor(kept), true, System.err.charset()))
            pipeIn = from
            terminal = kept
            reader = Thread(::relay, "vektor-native-output").apply { isDaemon = true; start() }
        }
    }

    /** Runs [block] with standard error where it was, for a program that takes the terminal over: an editor */
    @Synchronized
    fun <T> aside(block: () -> T): T {
        if (terminal < 0) return block()
        val pipe = Libc.dup(STDERR)
        Libc.dup2(terminal, STDERR)
        try {
            return block()
        } finally {
            Libc.dup2(pipe, STDERR)
            Libc.close(pipe)
        }
    }

    /** Puts standard error back, once the lines on their way are said: before the process ends */
    @Synchronized
    fun release() {
        if (terminal < 0) return
        // The pipe's last writer goes, so the reader comes to its end
        Libc.dup2(terminal, STDERR)
        reader?.join(1_000)
        terminal = -1
    }

    private val colors = Regex("\u001b\\[[0-9;?]*[a-zA-Z]")

    private fun relay() {
        val from = pipeIn
        runCatching {
            Incoming(from).bufferedReader().forEachLine { line ->
                val text = line.replace(colors, "").trimEnd()
                if (text.isNotEmpty()) runCatching { logInternal("native: $text") }
            }
        }
        Libc.close(from)
    }

    private class Incoming(private val fd: Int) : InputStream() {
        override fun read(): Int = ByteArray(1).let { if (read(it, 0, 1) < 1) -1 else it[0].toInt() and 0xff }
        override fun read(b: ByteArray, off: Int, len: Int): Int = if (len == 0) 0 else Libc.read(fd, b, off, len).let { if (it <= 0) -1 else it }
    }

    private class Descriptor(private val fd: Int) : OutputStream() {
        override fun write(b: Int) = write(byteArrayOf(b.toByte()), 0, 1)
        override fun write(b: ByteArray, off: Int, len: Int) {
            var at = off
            while (at < off + len) {
                val n = Libc.write(fd, b, at, off + len - at)
                if (n <= 0) throw java.io.IOException("standard error is closed")
                at += n
            }
        }
    }

    /** The six calls of the C library this takes; a process it starts gets none of the descriptors made here */
    private object Libc {
        private val int = ValueLayout.JAVA_INT
        private val long = ValueLayout.JAVA_LONG
        private val pointer = ValueLayout.ADDRESS

        private fun call(name: String, result: ValueLayout, vararg of: ValueLayout) = Linker.nativeLinker().run {
            downcallHandle(defaultLookup().find(name).orElseThrow(), FunctionDescriptor.of(result, *of))
        }

        private val dup = call("dup", int, int)
        private val dup2 = call("dup2", int, int, int)
        private val close = call("close", int, int)
        private val pipe = call("pipe", int, pointer)
        private val read = call("read", long, int, pointer, long)
        private val write = call("write", long, int, pointer, long)

        fun dup(fd: Int): Int = dup.invokeWithArguments(fd) as Int
        fun dup2(fd: Int, onto: Int): Int = dup2.invokeWithArguments(fd, onto) as Int
        fun close(fd: Int): Int = close.invokeWithArguments(fd) as Int

        fun pipe(): Pair<Int, Int> = Arena.ofConfined().use { arena ->
            val both = arena.allocate(int, 2)
            check(pipe.invokeWithArguments(both) as Int == 0) { "no pipe" }
            both.getAtIndex(int, 0) to both.getAtIndex(int, 1)
        }

        fun read(fd: Int, into: ByteArray, off: Int, len: Int): Int = Arena.ofConfined().use { arena ->
            val buffer = arena.allocate(len.toLong())
            val n = (read.invokeWithArguments(fd, buffer, len.toLong()) as Long).toInt()
            if (n > 0) MemorySegment.copy(buffer, ValueLayout.JAVA_BYTE, 0, into, off, n)
            n
        }

        fun write(fd: Int, from: ByteArray, off: Int, len: Int): Int = Arena.ofConfined().use { arena ->
            val buffer = arena.allocate(len.toLong())
            MemorySegment.copy(from, off, buffer, ValueLayout.JAVA_BYTE, 0, len)
            (write.invokeWithArguments(fd, buffer, len.toLong()) as Long).toInt()
        }
    }
}

/** Runs [command] with this terminal as its own, standard error too, and waits; its exit code */
internal fun runAtTerminal(command: List<String>): Int = NativeOutput.aside { ProcessBuilder(command).inheritIO().start().waitFor() }
