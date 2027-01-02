package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.window.controller.util.HoldsMemory
import modelrt.LanguageModels
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.runtime.PictureReader
import org.example.project.components.terminal.window.controller.runtime.PictureRules
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicInteger

/**
 * A GGUF that reads pictures, with the projector ("mmproj") beside it, on ExecuTorch by AmieConversion's [LanguageModels]:
 *
 * ```
 * model.gguf + mmproj.gguf ──▶ one model of transformers ──▶ model.pte: vision_encoder, token_embedding, text_decoder
 * ```
 * Kept and checked as [GgufPrograms] does any other. A projector of a kind not read leaves the GGUF a text model.
 */
internal object PicturePrograms {
    /** A picture is up to 17 tiles of 64 tokens, and a full page of print as many again and more */
    const val TOKENS = 4096

    private val PROJECTOR = Regex("(^|[-_.])mmproj([-_.]|$)", RegexOption.IGNORE_CASE)

    fun isProjector(name: String): Boolean = PROJECTOR.containsMatchIn(name)

    /** The projector beside [gguf]: the one of its folder, or of several models' the one named for it; full precision first */
    fun projectorOf(gguf: File): File? {
        val all = gguf.absoluteFile.parentFile?.listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) }.orEmpty().sortedBy { it.name }
        val (projectors, models) = all.partition { isProjector(it.name) }
        fun model(name: String) = name.lowercase().removeSuffix(".gguf").replace(PROJECTOR, "").replace(Regex("[-_.](q\\d\\w*|iq\\d\\w*|b?f(p)?(16|32))$"), "")
        val own = projectors.filter { model(it.name) == model(gguf.name) }
        val fits = own.ifEmpty { if (models.map { model(it.name) }.distinct().size == 1) projectors else emptyList() }
        return fits.minByOrNull { p -> listOf("f16", "f32", "q8").indexOfFirst { it in p.name.lowercase() }.let { if (it < 0) 9 else it } }
    }

    /** [gguf] and its [projector] as [output], in 8 bits, checked on one tile and a question; the files and what the check said */
    fun make(gguf: Gguf, projector: File, work: File, output: File, note: ModelChecks.Target, step: (Int) -> Unit, force: Boolean = false): Made {
        val llm = ModelConversions.pipeline.languageModels
        step(0)
        val read = llm.unpackPictures(gguf.file.toPath(), projector.toPath(), File(work, "source").toPath())
        step(1)
        val program = llm.exportPictures(read.source, output.toPath(), TOKENS)
        if (force) return Made(read, listOf(program.pte) + program.ptd, GgufPrograms.NOT_TESTED)
        step(2)
        val tile = File(work, "tile.bin")
        val reference = llm.referencePictures(read.source, "Describe this image.", tile.toPath())
        val numbers = FloatArray((tile.length() / 4).toInt()).also { ByteBuffer.wrap(tile.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(it) }
        val logits = Reader(ProgramFiles(program.pte.toFile(), program.ptd.map { it.toFile() }), PictureRules.of(File(work, "source"))).use { r ->
            r.show(listOf(r.look(numbers)))
            r.step(reference.ids, 0)
        }
        val works = LanguageModels.works(logits, reference)
        if (!works.passed) {
            ModelChecks.failed(note, works.reason ?: "it failed", works.steps)
            throw ModelCheckFailedException(gguf.name, "its ExecuTorch program is broken: ${works.reason}; it was not kept", recorded = false)
        }
        return Made(read, listOf(program.pte) + program.ptd, LanguageModels.check(logits, reference))
    }

    data class Made(val read: modelrt.GgufSource, val files: List<java.nio.file.Path>, val check: modelrt.verify.Verification)

    /** Such a program as a text model's [PictureReader]: the KV cache is its own */
    class Reader(files: ProgramFiles, override val rules: PictureRules, bounded: Boolean = false) : PictureReader, HoldsMemory {
        private val model: Model = files.openMeasured(bounded)
        override val holders: List<Any> get() = listOf(model)
        override val details = model.details(bounded)
        private val count = AtomicInteger()
        private var seen: List<FloatArray> = emptyList()
        private var next = 0
        override val runtime = "executorch"
        override val capacity = TOKENS
        override val runs: Int get() = count.get()

        override fun look(tile: FloatArray): FloatArray =
            call("vision_encoder", Tensor.of(tile, 1, 3, rules.side.toLong(), rules.side.toLong())).also { count.incrementAndGet() }

        override fun show(seen: List<FloatArray>) { this.seen = seen; next = 0 }

        override fun step(tokens: LongArray, position: Int): FloatArray {
            count.incrementAndGet()
            val n = tokens.size
            val rows = call("token_embedding", Tensor.of(tokens, 1, n.toLong()))
            val width = rows.size / n
            tokens.forEachIndexed { i, token ->
                if (token != rules.image) return@forEachIndexed
                val tile = seen.getOrNull(next / rules.tokens) ?: throw IllegalArgumentException("the text has a picture's token and no picture was given for it")
                val from = next++ % rules.tokens * width
                tile.copyInto(rows, i * width, from, from + width)
            }
            val all = call("text_decoder", Tensor.of(rows, 1, n.toLong(), width.toLong()), Tensor.of(LongArray(n) { position + it.toLong() }, n.toLong()))
            // Of all it read, or of the last alone
            return if (all.size % n == 0 && all.size / n > width) all.copyOfRange(all.size - all.size / n, all.size) else all
        }

        private fun call(method: String, vararg inputs: Tensor): FloatArray {
            val out = model.run(method, inputs.toList())
            return try { out.first().toFloatArray() } finally { out.forEach { it.close() } }
        }

        override fun reset() = show(emptyList())

        override fun close() = model.close()
    }
}
