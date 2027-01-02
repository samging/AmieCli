package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.window.controller.util.HoldsMemory
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import org.example.project.components.terminal.window.controller.runtime.Rewriter
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

/**
 * A GGUF of T5's kind on ExecuTorch: one half reads a text whole, the other writes another of it token by token (a correction,
 * a summary, a commit message), looking at what was read. Made and kept as [GgufPrograms] does any other.
 */
internal object PairPrograms {
    /** The architectures of GGUF files that are such */
    val ARCHITECTURES = setOf("t5")

    /** The most tokens it writes, and the most it reads (pairs.py's READ) */
    const val WRITTEN = 512
    const val READ = 1024

    /** Whether the program kept in [dir] is such, by the config beside it */
    fun isIn(dir: File): Boolean = said(dir, "model_type") in ARCHITECTURES

    private fun said(dir: File, key: String): String? = File(dir, "config.json").takeIf { it.isFile }
        ?.let { runCatching { Json.parseToJsonElement(it.readText()).jsonObject[key]?.jsonPrimitive?.content }.getOrNull() }

    /** The token a text is written from, by the config in [dir] */
    fun startOf(dir: File): Long = said(dir, "decoder_start_token_id")?.toLongOrNull() ?: 0

    /** Such a program as a text model's [Rewriter] */
    class Writer(files: ProgramFiles, override val start: Long, bounded: Boolean = false) : Rewriter, HoldsMemory {
        private val model: Model = files.openMeasured(bounded)
        override val holders: List<Any> get() = listOf(model)
        override val details = model.details(bounded)
        private val count = AtomicInteger()
        private var read = FloatArray(0)
        private var length = 0
        override val runtime = "executorch"
        override val capacity = WRITTEN
        override val longest = READ
        override val runs: Int get() = count.get()

        override fun read(tokens: LongArray) {
            // The program was made for two tokens or more; a text of one has its end beside it, or is read twice
            val ids = if (tokens.size == 1) longArrayOf(tokens[0], tokens[0]) else tokens
            read = call("text_encoder", Tensor.of(ids, 1, ids.size.toLong()))
            length = ids.size
        }

        override fun step(tokens: LongArray, position: Int): FloatArray {
            check(length > 0) { "nothing was read to write from" }
            var logits = FloatArray(0)
            tokens.forEachIndexed { i, token ->
                logits = call("text_decoder", Tensor.of(longArrayOf(token), 1, 1), Tensor.of(read, 1, length.toLong(), (read.size / length).toLong()),
                    Tensor.of(longArrayOf(position + i.toLong()), 1))
            }
            return logits
        }

        private fun call(method: String, vararg inputs: Tensor): FloatArray {
            count.incrementAndGet()
            val out = model.run(method, inputs.toList())
            return try { out.first().toFloatArray() } finally { out.forEach { it.close() } }
        }

        override fun reset() { read = FloatArray(0); length = 0 }

        override fun close() = model.close()
    }
}
