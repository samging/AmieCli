package org.example.project.components.terminal.initModelOptimized

import org.example.project.components.terminal.conversion.measured
import org.example.project.components.terminal.conversion.openMeasured
import org.example.project.components.terminal.window.controller.util.HoldsMemory
import modelrt.LanguageModels
import modelrt.LlmSource
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.ConvertedHome
import org.example.project.components.terminal.conversion.Gguf
import org.example.project.components.terminal.conversion.GgufPrograms
import org.example.project.components.terminal.conversion.MlxPrograms
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.PairPrograms
import org.example.project.components.terminal.conversion.PicturePrograms
import org.example.project.components.terminal.conversion.ProgramFiles
import org.example.project.components.terminal.conversion.ProgramLength
import org.example.project.components.terminal.conversion.TaskProgress
import org.example.project.components.terminal.conversion.details
import org.example.project.components.terminal.conversion.open
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.runtime.Decoder
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.runtime.PictureRules
import org.example.project.components.terminal.window.controller.runtime.TextModel
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.components.terminal.window.controller.runtime.TextSetup
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

/**
 * initModelOptimized of a text model (AMP/models/text/<name>) on ExecuTorch. Its ONNX is an ONNX Runtime GenAI build that
 * no converter reads, so the program is exported from the Hugging Face weights it was built from (its [origin]) by
 * AmieConversion's llm2pte: a static KV cache inside the program, int4 linear layers on XNNPACK. Kept in
 * AMP/models/ptdPte/<name>/<name>.pte with its record and never exported again while it is there; checked once against
 * the original weights in float32. A broken program (another vocabulary, NaN, logits that no longer resemble the
 * original's) is removed and noted in AMP/models/checks.json; one that works but answers less like the original (a
 * small model loses more to int4 weights) is kept and runs, with a warning each time it opens. It answers as the text
 * model initModel opens does (same tokenizer, chat format and sampling), only its [Decoder] differs.
 */
internal object TextOptim {
    /** The repos the app's own text models were built from, when their folder doesn't say */
    private val KNOWN = mapOf(
        "qwen3-0.6b" to "Qwen/Qwen3-0.6B",
        "llama3.2-3b" to "meta-llama/Llama-3.2-3B-Instruct",
        "llama3.2-1b" to "meta-llama/Llama-3.2-1B-Instruct",
    )

    const val MAX_SEQ_LEN = 1024
    private const val QLINEAR = "8da4w"

    /** How a program is exported now: one exported another way (an older llm2pte) is exported again */
    const val EXPORT = "llm2pte: custom sdpa and kv cache, 8da4w linear, 8w embeddings"

    fun open(name: String, origin: String?, say: (String) -> Unit, force: Boolean = false, by: OptimCall = OptimCall.OPTIMIZED): Pair<ModelSession, Boolean> =
        onGpu(name, say, null, force, by) { MlxPrograms.of(name, originOf(name, origin, by)) } ?:
        ModelSessions.acquire(keyOf(name, by), "text model on ExecuTorch", File(TextModels.folder(name), "sessions.log")) {
            val pte = kept(name, origin, say, force, by)
            TextModel(name, TextModels.folder(name)) { decoderOf(pte, MAX_SEQ_LEN, by) }
        }

    /** [gguf] on ExecuTorch ([GgufPrograms]), its program for [tokens] at least: a chat as its own template writes it, or text it goes on with */
    fun open(gguf: Gguf, say: (String) -> Unit, tokens: Int? = null, force: Boolean = false, by: OptimCall = OptimCall.OPTIMIZED): Pair<ModelSession, Boolean> {
        onGpu(gguf.name, say, tokens, force, by) { MlxPrograms.of(gguf) }?.let { return it.keeping(gguf.name, tokens, by) }
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, gguf.name)
        return ModelSessions.acquire(keyOf(gguf.name, by), "GGUF on ExecuTorch", File(dir, "sessions.log")) {
            val files = GgufPrograms.pteOf(gguf, by.init, say, tokens, force)
            ProgramLength.tooBig(files, ProgramLength.configIn(dir))?.let { say("${by.init}: warning: ${gguf.name}: $it") }
            val setup = TextSetup.hub(listOf(dir)) ?: throw IllegalStateException("${by.init}(\"${gguf.name}\"): its tokenizer.json is gone from ${dir.path}; delete the folder to convert it again")
            val decoder = if (File(dir, PictureRules.FILE).isFile) PicturePrograms.Reader(files, PictureRules.of(dir), by.bounded)
                else if (PairPrograms.isIn(dir)) PairPrograms.Writer(files, PairPrograms.startOf(dir), by.bounded) else decoderOf(files, files.tokens, by)
            TextModel(gguf.name, setup, decoder)
        }.keeping(gguf.name, tokens, by)
    }

    /** One open already keeps what it was opened for: refused when that is less than [tokens] */
    private fun Pair<ModelSession, Boolean>.keeping(name: String, tokens: Int?, by: OptimCall): Pair<ModelSession, Boolean> = also { (session, new) ->
        val kept = if (new || tokens == null) null else (session.getStatus() as? Map<*, *>)?.get("tokens kept") as? Int
        check(kept == null || kept >= tokens!!) { "${by.init}(\"$name\"): it is open as #${session.id} with a program of $kept tokens; close that one to open it with sequenceLength = $tokens" }
    }

    /**
     * [name] on the GPU of this Mac ([MlxPrograms]), when `--gpu` asks for it; null when it wasn't asked for or can't be, which
     * [say] hears: it runs on the CPU then
     */
    private fun onGpu(name: String, say: (String) -> Unit, tokens: Int?, force: Boolean, by: OptimCall, origin: () -> MlxPrograms.Origin): Pair<ModelSession, Boolean>? {
        if (!MlxPrograms.wanted(name, by.init, by.bounded, say)) return null
        val dir = MlxPrograms.folderOf(name)
        return try {
            ModelSessions.acquire(gpuKeyOf(name), "text model on ExecuTorch, on the GPU", File(dir, "sessions.log")) {
                val files = MlxPrograms.pteOf(origin(), by.init, say, tokens, force)
                // A text model of the app's own has a tokenizer and a chat format of its own
                val setup = if (TextModels.has(name)) null else TextSetup.hub(listOf(dir))
                    ?: throw MlxPrograms.NotOnMlx("its tokenizer.json is gone from ${dir.path}; delete the folder to convert it again")
                val open = {
                    val model = files.measured { MlxPrograms.open(files) }
                    ProgramDecoder(files.tokens, details = MlxPrograms.details(), atOnce = ProgramDecoder.GPU_TOKENS_AT_ONCE, program = model, closes = model::close) { model.run("forward", it.toList()) }
                }
                if (setup == null) TextModel(name, TextModels.folder(name)) { open() } else TextModel(name, setup, open())
            }
        } catch (e: MlxPrograms.NotOnMlx) {
            say("${by.init}: $name runs on the CPU, --gpu or not: ${e.why}")
            null
        }
    }

    private fun gpuKeyOf(name: String) = "$name (executorch, gpu)"

    /** The program [session], one of [open]'s, runs: another file on the GPU than on the CPU */
    fun programOf(session: ModelSession, name: String): File =
        if (session.name == gpuKeyOf(name)) MlxPrograms.fileOf(name) else File(ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, name), "$name.pte")

    /** The session of [name]: a bounded one beside one that has its weights in memory */
    private fun keyOf(name: String, by: OptimCall) = if (by.bounded) "$name (executorch, bounded)" else "$name (executorch)"

    /** The repo [name] was built from: [origin] when given, else its source.json's base model on the Hub, else [KNOWN] */
    fun originOf(name: String, origin: String?, by: OptimCall = OptimCall.OPTIMIZED): String = origin?.trim()?.takeIf { it.isNotEmpty() }
        ?: KNOWN[name.lowercase()]
        ?: throw IllegalArgumentException(
            "${by.init}(\"$name\"): it is an ONNX Runtime GenAI build, exported to ExecuTorch from the Hugging Face weights it was built from, " +
                "and which those are isn't known; name them: ${by.init}(\"$name\", from = \"owner/repo\")")

    private fun kept(name: String, origin: String?, say: (String) -> Unit, force: Boolean, by: OptimCall): ProgramFiles {
        val repo = originOf(name, origin, by)
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, name)
        val pte = File(dir, "$name.pte")
        val target = ModelChecks.Target("$name (pte)", "pte:" + runCatching { pte.canonicalPath }.getOrDefault(pte.absolutePath) + "|" + repo, pte)
        val record = ConvertedHome.read(pte)
        if (pte.isFile && record != null && record.source == "hf:$repo" && (record.route.endsWith("($EXPORT)") || force && record.route.endsWith("($EXPORT)${GgufPrograms.UNTESTED}"))) {
            say("${by.init}: $name: AMP/models/ptdPte/$name/${pte.name}, exported ${record.convertedAt.take(10)} from $repo: not exported again")
            record.warning?.let { say("${by.init}: warning: $name: $it") }
            return ProgramFiles(pte, record.files.drop(1).map { File(dir, it) })
        }
        val note = ModelChecks.Target("$name (pte)", "pte-failed:$repo|works at cosine ${LanguageModels.MIN_WORKING_COSINE}", null)
        ModelChecks.recordOf(note)?.takeIf { !it.passed && !force }?.let { throw ModelCheckFailedException(
            name, "its ExecuTorch program from $repo failed its check on ${it.at.take(10)} (${it.reason}) and was removed; initModel(\"$name\") runs it on ONNX Runtime", recorded = true) }

        val llm = ModelConversions.pipeline.languageModels
        if (record != null) say("${by.init}: $name: its program was exported another way (${record.route}); exported again")
        val steps = listOf("download $repo", "export to pte (int4, $MAX_SEQ_LEN tokens)", "check against $repo")
        return TaskProgress.track("converting $name", steps) { step ->
            step(0)
            val source: LlmSource = llm.download(repo)
            step(1)
            dir.mkdirs()
            val program = llm.export(source, pte.toPath(), MAX_SEQ_LEN, QLINEAR)
            val files = ProgramFiles(pte, program.ptd.map { it.toFile() })
            step(2)
            val (works, check) = if (force) GgufPrograms.NOT_TESTED to GgufPrograms.NOT_TESTED else {
                val reference = llm.reference(source)
                val logits = ModelConversions.pipeline.loadPte(pte.toPath(), program.ptd).use { model -> GgufPrograms.lastLogits(model, reference.ids) }
                LanguageModels.works(logits, reference) to LanguageModels.check(logits, reference)
            }
            val all = listOf(pte) + files.data
            if (!works.passed) {
                ModelChecks.failed(note, works.reason ?: "it failed", works.steps)
                ModelConversions.discard(all, "it is broken against $repo, ${works.reason}")
                throw ModelCheckFailedException(name, "its ExecuTorch program from $repo is broken: ${works.reason}; it was removed", recorded = false)
            }
            // It runs: what it loses to int4 weights is the model's, said each time it opens, not a reason to refuse it
            val warning = check.reason?.let { "its int4 program answers less like the original $repo ($it): expect answers that differ from the original's" }
            ConvertedHome.write(pte, ConvertedHome.Record(
                "pte", all.map { it.name }, "hf:$repo", emptyList(),
                ConvertedHome.Options(null, "xnnpack", QLINEAR, MAX_SEQ_LEN.toLong()),
                "hf weights @ ${source.revision.take(12)} -> pte ($EXPORT)" + (if (force) GgufPrograms.UNTESTED else ""), ConvertedHome.now(), program.seconds, warning,
            ))
            ModelChecks.forget(target)
            ModelFolders.amp.logChange("converted hf:$repo@${source.revision.take(12)} -> AMP/models/ptdPte/$name/${pte.name} ($EXPORT; xnnpack, $MAX_SEQ_LEN tokens) in ${program.seconds} s" +
                (if (record != null) ", in place of the one before" else "") + "; ${check.steps.joinToString("; ")}")
            say("${by.init}: $name: exported from $repo in ${program.seconds} s and checked: ${check.steps.joinToString("; ")}")
            warning?.let { say("${by.init}: warning: $name: $it") }
            files
        }
    }

    /** The [ProgramDecoder] of the program in [files], closed with it */
    private fun decoderOf(files: ProgramFiles, capacity: Int, by: OptimCall): Decoder {
        val model: Model = files.openMeasured(by.bounded)
        return ProgramDecoder(capacity, by.bounded, model.details(by.bounded), program = model, closes = model::close) { model.run("forward", it.toList()) }
    }
}

/**
 * A text model's steps on its ExecuTorch program, which [run] runs: the KV cache is the program's own, kept between runs. A
 * run answers a row of scores for every token it reads (1 MB each for a Gemma) in memory the program keeps, so a prompt is
 * read [TOKENS_AT_ONCE] tokens at a time, which is as fast as more, and a [bounded] one in smaller parts, which is a little slower
 */
internal class ProgramDecoder(
    override val capacity: Int, bounded: Boolean = false, override val details: Map<String, Any> = emptyMap(),
    private val atOnce: Int = if (bounded) BOUNDED_TOKENS_AT_ONCE else TOKENS_AT_ONCE,
    private val program: Any? = null, private val closes: () -> Unit = {}, private val run: (Array<Tensor>) -> List<Tensor>,
) : Decoder, HoldsMemory {
    override val holders: List<Any> get() = listOfNotNull(program)
    private val count = AtomicInteger()
    override val runtime = "executorch"
    override val runs: Int get() = count.get()
    override val stride: Int get() = maxOf(atOnce, TextModels.promptChunk)

    override fun step(tokens: LongArray, position: Int): FloatArray {
        val last = (tokens.size - 1) / atOnce * atOnce
        for (from in 0 until last step atOnce) read(tokens.copyOfRange(from, from + atOnce), position + from)
        return read(tokens.copyOfRange(last, tokens.size), position + last)
    }

    private fun read(tokens: LongArray, position: Int): FloatArray {
        count.incrementAndGet()
        val out = run(arrayOf(
            Tensor.of(tokens, 1, tokens.size.toLong()),
            Tensor.of(LongArray(tokens.size) { position + it.toLong() }, tokens.size.toLong()),
        ))
        return try {
            out.first().let { it.lastFloats(it.shape.last().toInt()) }
        } finally {
            out.forEach { it.close() }
        }
    }

    // A static cache, and MLX's goes back to where a run starts: what is past the position a new text starts at is masked by the positions it is given
    override fun reset() {}

    override fun close() = closes()

    companion object {
        const val TOKENS_AT_ONCE = 64
        const val BOUNDED_TOKENS_AT_ONCE = 32

        /** On MLX, whose program answers for the last token only, a run of more is faster: as many as it takes (mlx.py's AT_ONCE) */
        const val GPU_TOKENS_AT_ONCE = 512
    }
}
