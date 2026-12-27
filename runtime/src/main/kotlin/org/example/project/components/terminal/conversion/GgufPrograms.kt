package org.example.project.components.terminal.conversion

import modelrt.LanguageModels
import modelrt.convert.ConversionException
import modelrt.runtime.Model
import modelrt.runtime.Tensor
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.util.deleteTree
import java.io.File

/** A GGUF file and the name its programs are kept under */
data class Gguf(val name: String, val file: File)

/** An ExecuTorch program and the weights beside it */
data class ProgramFiles(val pte: File, val data: List<File>)

/**
 * A language model in a GGUF, llama.cpp's file, on ExecuTorch, by AmieConversion's llm2pte:
 *
 * ```
 * model.gguf ──▶ config, tokenizer, weights ──▶ program.pt2 ──▶ model.pte (+ .ptd)
 * ```
 * The header has all of it: the architecture, the tokenizer, the chat template. initModOptim runs the .pte, convertMod
 * writes the .pt2 or the .pte. A program is kept in `AMP/models/ptdPte/<name>` with its tokenizer and made again only when the
 * GGUF changes; it is checked once against the GGUF's own weights in float32, which are deleted after.
 */
object GgufPrograms {
    const val TOKENS = 1024

    /**
     * Up to so many parameters the linear layers are kept in 8 bits: 4 cost a small model its answers (Gemma 3 270M: cosine
     * 0.75 to its own logits, 0.99 in 8), and it is no faster for them. A bigger one takes 4, for the memory
     */
    const val EIGHT_BITS_UP_TO = 1_500_000_000L

    private const val ROUTE = "gguf -> pt2 -> pte (llm2pte 1: custom sdpa and kv cache, 8w embeddings)"

    /** What [what] names when it is a GGUF: a file or a folder by its path, or an import that has no format initMod runs; else null */
    fun find(what: String): Gguf? {
        val name = what.trim()
        if (name.endsWith(".gguf", ignoreCase = true)) return Gguf(File(name).name.dropLast(5), ImportedModels.expand(name).absoluteFile)
        val folders = runCatching { ModelFolders.amp.typesOf(name) }.getOrDefault(emptyList())
        val own = folders.firstOrNull { it.first == ModelFolders.ModelType.GGUF }?.second
            // One brought in as another format keeps that one; only what was made of the GGUF is beside it otherwise
            ?.takeIf { folders.none { (type, _) -> type !in setOf(ModelFolders.ModelType.GGUF, ModelFolders.ModelType.PT2, ModelFolders.ModelType.PTD_PTE) } }
            ?: ImportedModels.expand(name).takeIf { ImportedModels.looksLikePath(name) && it.isDirectory } ?: return null
        val scan = ImportedModels.scanPath(own)
        // A folder with a model initMod runs is that model; weights nothing runs (safetensors) don't hide a GGUF
        if (scan.candidates.any { it.format.supported }) return null
        return scan.candidates.firstOrNull { it.format == ModelFormat.GGUF }?.let { Gguf(own.name, it.file.absoluteFile) }
    }

    /** The program of [gguf], made when there is none of it as it is now, with its tokenizer beside it; [say] hears what was done */
    fun pteOf(gguf: Gguf, caller: String, say: (String) -> Unit): ProgramFiles {
        require(gguf.file.isFile) { "$caller: no GGUF at ${gguf.file.path}" }
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, gguf.name)
        val pte = File(dir, "${gguf.name}.pte")
        return ConvertedHome.locked(pte) {
            current(gguf, pte)?.let { record ->
                say("$caller: ${gguf.name}: AMP/models/ptdPte/${gguf.name}/${pte.name}, converted ${record.convertedAt.take(10)} from ${gguf.file.name}: not converted again")
                record.warning?.let { say("$caller: warning: ${gguf.name}: $it") }
                return@locked ProgramFiles(pte, record.files.drop(1).map { File(dir, it) })
            }
            // A program that failed its check isn't made again of the same file
            val note = ModelChecks.Target("${gguf.name} (pte)", "pte-failed:gguf:${gguf.file.path}|$ROUTE", gguf.file)
            ModelChecks.refuseIfFailed(note)
            if (pte.isFile && ConvertedHome.read(pte)?.route?.startsWith("gguf") == false) throw IllegalStateException(
                "$caller: AMP/models/ptdPte/${gguf.name} holds a program of another model; give the GGUF another name")
            make(gguf, dir, pte, note, say, caller)
        }
    }

    private fun make(gguf: Gguf, dir: File, pte: File, note: ModelChecks.Target, say: (String) -> Unit, caller: String): ProgramFiles {
        val work = File(dir.parentFile, ".gguf-${gguf.name}")
        work.deleteTree()
        val began = System.nanoTime()
        try {
            return TaskProgress.track("converting ${gguf.name}", listOf("reading ${gguf.file.name}", "export to pt2", "pt2 to pte", "check against ${gguf.file.name}")) { step ->
                val llm = ModelConversions.pipeline.languageModels
                step(0)
                val read = llm.unpack(gguf.file.toPath(), File(work, "source").toPath())
                val bits = bitsOf(read.parameters)
                step(1)
                val pt2 = File(work, "${gguf.name}.pt2")
                llm.exportProgram(read.source, pt2.toPath(), TOKENS, bits)
                // What the check compares with, now: the weights are twice the GGUF, and gone before the .pte is written
                val reference = llm.reference(read.source)
                File(work, "source").listFiles { f -> f.name.endsWith(".safetensors") }?.forEach { it.delete() }
                step(2)
                val made = llm.lower(pt2.toPath(), File(work, pte.name).toPath())
                pt2.delete()
                step(3)
                val logits = ModelConversions.pipeline.loadPte(made.first(), made.drop(1)).use { lastLogits(it, reference.ids) }
                val works = LanguageModels.works(logits, reference)
                if (!works.passed) {
                    ModelChecks.failed(note, works.reason ?: "it failed", works.steps)
                    throw ModelCheckFailedException(gguf.name, "its ExecuTorch program is broken: ${works.reason}; it was not kept", recorded = false)
                }
                val check = LanguageModels.check(logits, reference)
                val warning = check.reason?.let { "its program answers less like the GGUF ($it): expect answers that differ from it" }
                carry(File(work, "source"), dir)
                val files = ConvertedHome.moveInto(work, dir, made.map { it.fileName.toString() })
                val seconds = (System.nanoTime() - began) / 1_000_000 / 1000.0
                record(gguf, "pte", files, bits, seconds, warning)
                say("$caller: ${gguf.name}: ${read.architecture}, ${read.parameters / 1_000_000}M parameters, ${read.quantization}: converted in $seconds s and checked: ${check.steps.joinToString("; ")}")
                warning?.let { say("$caller: warning: ${gguf.name}: $it") }
                ProgramFiles(files.first(), files.drop(1))
            }
        } catch (e: ConversionException) {
            throw IllegalStateException("$caller(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
        } finally {
            work.deleteTree()
        }
    }

    /** convertMod of a GGUF: its .pt2 or its .pte, in [output] (a file or a folder) or in `AMP/models/<type>/<name>` */
    internal fun convert(gguf: Gguf, target: ModelFile, output: String?, say: (String) -> Unit): ConvertedModel {
        require(gguf.file.isFile) { "convertMod: no GGUF at ${gguf.file.path}" }
        if (target != ModelFile.PROGRAM && target != ModelFile.PTE) throw IllegalArgumentException(
            "convertMod: ${gguf.name} is a GGUF, which becomes \"pt2\" or \"pte\", not ${target.label}")
        val given = output?.takeIf { it.isNotBlank() }?.let(ImportedModels::expand)
        val out = when {
            given == null -> File(ConvertedHome.homeOf(ModelFolders.amp, ModelConversions.typeOf(target), gguf.name), "${gguf.name}.${target.extension}")
            given.extension.equals(target.extension, ignoreCase = true) -> given
            given.extension.isNotEmpty() && !given.isDirectory -> throw IllegalArgumentException("convertMod: ${given.name} is no .${target.extension} file; give one, or a folder")
            else -> File(given, "${gguf.name}.${target.extension}")
        }.absoluteFile
        if (target == ModelFile.PTE) {
            val kept = pteOf(gguf, "convertMod", say)
            if (given == null) return ConvertedModel(kept.pte, target, listOf(kept.pte) + kept.data, listOf("checked against ${gguf.file.name}"))
            out.parentFile.mkdirs()
            // The program finds its weights by key, so they may be named for the file they go with
            val files = (listOf(kept.pte) + kept.data).mapIndexed { i, f -> f.copyTo(if (i == 0) out else File(out.parentFile, out.nameWithoutExtension + f.name.removePrefix(kept.pte.nameWithoutExtension)), overwrite = true) }
            carry(kept.pte.parentFile, out.parentFile)
            return ConvertedModel(out, target, files, listOf("checked against ${gguf.file.name}"))
        }
        return ConvertedHome.locked(out) {
            if (current(gguf, out) != null) {
                say("${gguf.name}: kept, not converted: ${out.path}")
                return@locked ConvertedModel(out, target, listOf(out), listOf("kept, not converted"))
            }
            val work = File(out.parentFile, ".gguf-${gguf.name}")
            work.deleteTree()
            try {
                TaskProgress.track("converting ${gguf.name}", listOf("reading ${gguf.file.name}", "export to pt2")) { step ->
                    val llm = ModelConversions.pipeline.languageModels
                    step(0)
                    val read = llm.unpack(gguf.file.toPath(), File(work, "source").toPath())
                    step(1)
                    val seconds = llm.exportProgram(read.source, File(work, out.name).toPath(), TOKENS, bitsOf(read.parameters))
                    carry(File(work, "source"), out.parentFile)
                    ConvertedHome.moveInto(work, out.parentFile, listOf(out.name))
                    record(gguf, "pt2", listOf(out), bitsOf(read.parameters), seconds, null)
                }
            } catch (e: ConversionException) {
                throw IllegalStateException("convertMod(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
            } finally {
                work.deleteTree()
            }
            say("${gguf.name}: wrote ${out.path}; an ExportedProgram runs on no runtime here, convertMod(\"${gguf.name}\", \"pte\") makes the program that does")
            ConvertedModel(out, target, listOf(out), listOf("wrote ${out.name}"))
        }
    }

    private fun bitsOf(parameters: Long) = if (parameters <= EIGHT_BITS_UP_TO) "8da8w" else "8da4w"

    /** The record of [made] when it was made of [gguf] as it is now, by the route of today */
    private fun current(gguf: Gguf, made: File): ConvertedHome.Record? {
        val record = ConvertedHome.read(made)?.takeIf { made.isFile && it.route == ROUTE } ?: return null
        return when (val now = ConvertedHome.staleness(record, gguf.file.parentFile, listOf(gguf.file.name), record.options)) {
            ConvertedHome.Staleness.Current -> record
            is ConvertedHome.Staleness.Touched -> now.record.also { ConvertedHome.write(made, it) }
            is ConvertedHome.Staleness.Changed -> null
        }
    }

    private fun record(gguf: Gguf, target: String, files: List<File>, bits: String, seconds: Double, warning: String?) {
        ConvertedHome.write(files.first(), ConvertedHome.Record(
            target, files.map { it.name }, gguf.file.path, ConvertedHome.stamps(gguf.file.parentFile, listOf(gguf.file.name)),
            ConvertedHome.Options(null, "xnnpack", bits, TOKENS.toLong()), ROUTE, ConvertedHome.now(), seconds, warning))
        ModelFolders.amp.logChange("converted ${gguf.file.path} -> ${files.first().path} ($bits, $TOKENS tokens) in $seconds s")
    }

    /** What a text model reads beside its program */
    private fun carry(from: File, to: File) {
        to.mkdirs()
        listOf("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json").map { File(from, it) }.filter { it.isFile }
            .forEach { it.copyTo(File(to, it.name), overwrite = true) }
    }

    /** A converter's failure as one line: what Python raised, without its trace */
    private fun plain(message: String): String = message.substringBefore("\nTraceback").substringBefore("\n").replace(Regex("(RuntimeError|ValueError): "), "").replace(Regex("^amieconv\\.llm\\.\\w+ failed: |the unpack failed: "), "").replace("the unpack failed: ", "")

    /** The logits after the last of [ids], read in one run from position 0 */
    internal fun lastLogits(model: Model, ids: LongArray): FloatArray {
        val out = model.run("forward", listOf(Tensor.of(ids, 1, ids.size.toLong()), Tensor.of(LongArray(ids.size) { it.toLong() }, ids.size.toLong())))
        return try {
            val all = out.first().toFloatArray()
            val vocab = out.first().shape.last().toInt()
            all.copyOfRange(all.size - vocab, all.size)
        } finally {
            out.forEach { it.close() }
        }
    }
}
