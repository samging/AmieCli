package org.example.project.components.terminal.initModelOptimized

import modelrt.LanguageModels
import modelrt.LlmSource
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.ConvertedHome
import org.example.project.components.terminal.conversion.Gguf
import org.example.project.components.terminal.conversion.GgufPrograms
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.PairPrograms
import org.example.project.components.terminal.conversion.PicturePrograms
import org.example.project.components.terminal.conversion.ProgramFiles
import org.example.project.components.terminal.conversion.ProgramLength
import org.example.project.components.terminal.conversion.TaskProgress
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

    fun open(name: String, origin: String?, say: (String) -> Unit, force: Boolean = false): Pair<ModelSession, Boolean> =
        ModelSessions.acquire("$name (executorch)", "text model on ExecuTorch", File(TextModels.folder(name), "sessions.log")) {
            val pte = kept(name, origin, say, force)
            TextModel(name, TextModels.folder(name)) { decoderOf(pte, MAX_SEQ_LEN) }
        }

    /** [gguf] on ExecuTorch ([GgufPrograms]), its program for [tokens] at least: a chat as its own template writes it, or text it goes on with */
    fun open(gguf: Gguf, say: (String) -> Unit, tokens: Int? = null, force: Boolean = false): Pair<ModelSession, Boolean> {
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, gguf.name)
        return ModelSessions.acquire("${gguf.name} (executorch)", "GGUF on ExecuTorch", File(dir, "sessions.log")) {
            val files = GgufPrograms.pteOf(gguf, "initModelOptimized", say, tokens, force)
            ProgramLength.tooBig(files, ProgramLength.configIn(dir))?.let { say("initModelOptimized: warning: ${gguf.name}: $it") }
            val setup = TextSetup.hub(listOf(dir)) ?: throw IllegalStateException("initModelOptimized(\"${gguf.name}\"): its tokenizer.json is gone from ${dir.path}; delete the folder to convert it again")
            val decoder = if (File(dir, PictureRules.FILE).isFile) PicturePrograms.Reader(files, PictureRules.of(dir))
                else if (PairPrograms.isIn(dir)) PairPrograms.Writer(files, PairPrograms.startOf(dir)) else decoderOf(files, files.tokens)
            TextModel(gguf.name, setup, decoder)
        }.also { (session, new) ->
            val kept = if (new || tokens == null) null else (session.getStatus() as? Map<*, *>)?.get("tokens kept") as? Int
            check(kept == null || kept >= tokens!!) { "initModelOptimized(\"${gguf.name}\"): it is open as #${session.id} with a program of $kept tokens; close that one to open it with sequenceLength = $tokens" }
        }
    }

    /** The repo [name] was built from: [origin] when given, else its source.json's base model on the Hub, else [KNOWN] */
    fun originOf(name: String, origin: String?): String = origin?.trim()?.takeIf { it.isNotEmpty() }
        ?: KNOWN[name.lowercase()]
        ?: throw IllegalArgumentException(
            "initModelOptimized(\"$name\"): it is an ONNX Runtime GenAI build, exported to ExecuTorch from the Hugging Face weights it was built from, " +
                "and which those are isn't known; name them: initModelOptimized(\"$name\", from = \"owner/repo\")")

    private fun kept(name: String, origin: String?, say: (String) -> Unit, force: Boolean): ProgramFiles {
        val repo = originOf(name, origin)
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, name)
        val pte = File(dir, "$name.pte")
        val target = ModelChecks.Target("$name (pte)", "pte:" + runCatching { pte.canonicalPath }.getOrDefault(pte.absolutePath) + "|" + repo, pte)
        val record = ConvertedHome.read(pte)
        if (pte.isFile && record != null && record.source == "hf:$repo" && (record.route.endsWith("($EXPORT)") || force && record.route.endsWith("($EXPORT)${GgufPrograms.UNTESTED}"))) {
            say("initModelOptimized: $name: AMP/models/ptdPte/$name/${pte.name}, exported ${record.convertedAt.take(10)} from $repo: not exported again")
            record.warning?.let { say("initModelOptimized: warning: $name: $it") }
            return ProgramFiles(pte, record.files.drop(1).map { File(dir, it) })
        }
        val note = ModelChecks.Target("$name (pte)", "pte-failed:$repo|works at cosine ${LanguageModels.MIN_WORKING_COSINE}", null)
        ModelChecks.recordOf(note)?.takeIf { !it.passed && !force }?.let { throw ModelCheckFailedException(
            name, "its ExecuTorch program from $repo failed its check on ${it.at.take(10)} (${it.reason}) and was removed; initModel(\"$name\") runs it on ONNX Runtime", recorded = true) }

        val llm = ModelConversions.pipeline.languageModels
        if (record != null) say("initModelOptimized: $name: its program was exported another way (${record.route}); exported again")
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
            say("initModelOptimized: $name: exported from $repo in ${program.seconds} s and checked: ${check.steps.joinToString("; ")}")
            warning?.let { say("initModelOptimized: warning: $name: $it") }
            files
        }
    }

    /** The [ProgramDecoder] of the program in [files], closed with it */
    private fun decoderOf(files: ProgramFiles, capacity: Int): Decoder {
        val model: Model = ModelConversions.runners.loadPte(files.pte.toPath(), files.data.map { it.toPath() })
        return ProgramDecoder(capacity, model::close) { model.run("forward", it.toList()) }
    }
}

/** A text model's steps on its ExecuTorch program, which [run] runs: the KV cache is the program's own, kept between runs */
internal class ProgramDecoder(override val capacity: Int, private val closes: () -> Unit = {}, private val run: (Array<Tensor>) -> List<Tensor>) : Decoder {
    private val count = AtomicInteger()
    override val runtime = "executorch"
    override val runs: Int get() = count.get()

    override fun step(tokens: LongArray, position: Int): FloatArray {
        count.incrementAndGet()
        val out = run(arrayOf(
            Tensor.of(tokens, 1, tokens.size.toLong()),
            Tensor.of(LongArray(tokens.size) { position + it.toLong() }, tokens.size.toLong()),
        ))
        return try {
            val all = out.first().toFloatArray()
            val vocab = out.first().shape.last().toInt()
            all.copyOfRange(all.size - vocab, all.size)
        } finally {
            out.forEach { it.close() }
        }
    }

    // A static cache: what is past the position a new text starts at is masked by the positions it is given
    override fun reset() {}

    override fun close() = closes()
}
