package org.example.project.components.terminal.conversion

import modelrt.GgufSource
import modelrt.LanguageModels
import modelrt.LlmReference
import modelrt.convert.ConversionException
import modelrt.runtime.DType
import modelrt.runtime.Model
import modelrt.runtime.RuntimeModel
import modelrt.runtime.Tensor
import modelrt.verify.Verification
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.components.terminal.window.controller.runtime.PictureRules
import org.example.project.util.deleteTree
import java.io.File
import java.nio.file.Path

/** A GGUF file and the name its programs are kept under */
data class Gguf(val name: String, val file: File)

/** An ExecuTorch program and the weights beside it; [tokens]: how many it keeps, the question and the answer together */
data class ProgramFiles(val pte: File, val data: List<File>, val tokens: Int = ProgramLength.LEAST)

/**
 * A language model in a GGUF, llama.cpp's file, on ExecuTorch, by AmieConversion's llm2pte:
 *
 * ```
 * model.gguf ──▶ config, tokenizer, weights ──▶ program.pt2 ──▶ model.pte (+ .ptd)
 * ```
 * The header has all of it: the architecture, the tokenizer, the chat template. initModelOptimized runs the .pte, convertModel
 * writes the .pt2, the .pte, and for initModel a CoreML model or an AOTInductor package ([compiled]). A program is kept in `AMP/models/ptdPte/<name>` with its tokenizer and made again only when the
 * GGUF changes; it is checked once against the GGUF's own weights in float32, which are deleted after.
 */
object GgufPrograms {
    /**
     * Up to so many parameters the linear layers are kept in 8 bits: 4 cost a small model its answers (Gemma 3 270M: cosine
     * 0.75 to its own logits, 0.99 in 8), and it is no faster for them. A bigger one takes 4, for the memory
     */
    const val EIGHT_BITS_UP_TO = 1_500_000_000L

    /**
     * Up to so many a program that fails its check in 4 bits is made again in 8 (SmolLM2 1.7B writes nonsense in 4). Past it 8
     * bits are more than a Mac of 16 GB has room for beside the rest, and the 4 bit program stays, with a warning
     */
    const val EIGHT_BITS_INSTEAD_UP_TO = 5_000_000_000L

    private const val ROUTE = "gguf -> pt2 -> pte (llm2pte 2: custom sdpa and kv cache, 8w embeddings, sensitive layers in float)"

    private const val PICTURES = "gguf + mmproj -> pte (pictures 1: custom sdpa and kv cache, 8w embeddings)"
    /** Said after the route of a program that initModelOptimizedForce made without the comparison: only it opens one, initModelOptimized makes it again and compares */
    const val UNTESTED = ", not tested"

    internal val NOT_TESTED = Verification(true, null, listOf("not tested"), null)

    /** A program with ExecuTorch's kernels and 8 or 4 bits runs nowhere else: the other runtimes get one of standard operators, in float */
    private const val PLAIN = "gguf -> pt2 (plain 1: float, no cache) -> "

    /** The tokens a [compiled] model reads when nobody says: each token it writes reads all of them again */
    const val PLAIN_TOKENS = 512

    /** Every way a GGUF is converted now: a program made another way is made again */
    val ROUTES = "$ROUTE|$PICTURES"

    /** What [what] names when it is a GGUF: a file or a folder by its path, or an import that has no format initModel runs; else null */
    fun find(what: String): Gguf? {
        val name = what.trim()
        if (name.endsWith(".gguf", ignoreCase = true)) return Gguf(File(name).name.dropLast(5), ImportedModels.expand(name).absoluteFile)
        val folders = runCatching { ModelFolders.amp.typesOf(name) }.getOrDefault(emptyList())
        val own = folders.firstOrNull { it.first == ModelFolders.ModelType.GGUF }?.second
            // One brought in as another format keeps that one; only what was made of the GGUF is beside it otherwise
            ?.takeIf { folders.none { (type, _) -> type !in setOf(ModelFolders.ModelType.GGUF, ModelFolders.ModelType.PT2, ModelFolders.ModelType.PTD_PTE) } }
            ?: ImportedModels.expand(name).takeIf { ImportedModels.looksLikePath(name) && it.isDirectory } ?: return null
        val scan = ImportedModels.scanPath(own)
        // A folder with a model initModel runs is that model; weights nothing runs (safetensors) don't hide a GGUF
        if (scan.candidates.any { it.format.supported }) return null
        return scan.candidates.firstOrNull { it.format == ModelFormat.GGUF }?.let { Gguf(own.name, it.file.absoluteFile) }
    }

    /**
     * The program of [gguf], made when there is none of it as it is now, with its tokenizer beside it; [say] hears what was
     * done. One that keeps fewer tokens than [asked] is made again; one that keeps more, or any when none are asked, is taken.
     * [force]: made and taken without a comparison with the GGUF, whatever an earlier one said
     */
    fun pteOf(gguf: Gguf, caller: String, say: (String) -> Unit, asked: Int? = null, force: Boolean = false): ProgramFiles {
        require(gguf.file.isFile) { "$caller: no GGUF at ${gguf.file.path}" }
        val dir = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.PTD_PTE, gguf.name)
        val pte = File(dir, "${gguf.name}.pte")
        return ConvertedHome.locked(pte) {
            val projector = PicturePrograms.projectorOf(gguf.file)?.takeIf { p ->
                // Asked of the file, once: a kind not read leaves a text model
                ConvertedHome.read(pte)?.route?.removeSuffix(UNTESTED) == PICTURES || ModelConversions.pipeline.languageModels.projector(p.toPath()).let { (kind, read) ->
                    if (!read) say("$caller: ${gguf.name}: ${p.name} is a projector of the kind \"$kind\", which isn't read yet: a text model, without pictures")
                    read
                }
            }
            val route = if (projector == null) ROUTE else PICTURES
            if (projector != null) require(asked == null || asked <= PicturePrograms.TOKENS) { "$caller(\"${gguf.name}\"): a model that reads pictures keeps ${PicturePrograms.TOKENS} tokens; sequenceLength = $asked is more" }
            current(gguf, pte, projector, force)?.let { record ->
                val kept = record.options.sequenceLength.toInt()
                if (asked != null && kept < asked) {
                    say("$caller: ${gguf.name}: its program keeps $kept tokens and $asked are asked for: converted again")
                    return@let
                }
                say("$caller: ${gguf.name}: AMP/models/ptdPte/${gguf.name}/${pte.name}, converted ${record.convertedAt.take(10)} from ${gguf.file.name}: not converted again")
                record.warning?.let { say("$caller: warning: ${gguf.name}: $it") }
                return@locked ProgramFiles(pte, record.files.drop(1).map { File(dir, it) }, kept)
            }
            // A program that failed its check isn't made again of the same file
            val note = ModelChecks.Target("${gguf.name} (pte)", "pte-failed:gguf:${gguf.file.path}|$route", gguf.file)
            if (!force) ModelChecks.refuseIfFailed(note)
            if (pte.isFile && ConvertedHome.read(pte)?.route?.startsWith("gguf") == false) throw IllegalStateException(
                "$caller: AMP/models/ptdPte/${gguf.name} holds a program of another model; give the GGUF another name")
            if (projector != null) makePictures(gguf, projector, dir, pte, note, say, caller, force) else make(gguf, dir, pte, note, say, caller, asked, force)
        }
    }

    private fun make(gguf: Gguf, dir: File, pte: File, note: ModelChecks.Target, say: (String) -> Unit, caller: String, asked: Int?, force: Boolean): ProgramFiles {
        val work = File(dir.parentFile, ".gguf-${gguf.name}")
        work.deleteTree()
        val began = System.nanoTime()
        try {
            return TaskProgress.track("converting ${gguf.name}", listOf("reading ${gguf.file.name}", "export to pt2", "pt2 to pte", "check against ${gguf.file.name}")) { step ->
                val llm = ModelConversions.pipeline.languageModels
                step(0)
                var read = llm.unpack(gguf.file.toPath(), File(work, "source").toPath())
                var bits = bitsOf(read.parameters)
                val tokens = ProgramLength.of(gguf.name, asked, ProgramLength.configIn(File(work, "source")))
                var tried = attempt(gguf, read, bits, tokens, work, pte, step, force)
                val instead = instead(bits, read.parameters, tried.check)
                if (instead != null) {
                    say("$caller: ${gguf.name}: in ${plainBits(bits)} ${tried.check.reason}; made again in ${plainBits(instead)}, which takes about twice the memory")
                    tried.made.forEach { it.toFile().delete() }
                    bits = instead
                    step(0)
                    read = llm.unpack(gguf.file.toPath(), File(work, "source").toPath())
                    tried = attempt(gguf, read, bits, tokens, work, pte, step, force)
                }
                val (made, works, check) = tried
                if (!works.passed) {
                    ModelChecks.failed(note, works.reason ?: "it failed", works.steps)
                    throw ModelCheckFailedException(gguf.name, "its ExecuTorch program is broken: ${works.reason}; it was not kept", recorded = false)
                }
                val warning = check.reason?.let { "its program answers less like the GGUF ($it): expect answers that differ from it" }
                carry(File(work, "source"), dir)
                val files = ConvertedHome.moveInto(work, dir, made.map { it.fileName.toString() })
                val seconds = (System.nanoTime() - began) / 1_000_000 / 1000.0
                record(gguf, "pte", files, bits, tokens, seconds, warning, tested = !force)
                say("$caller: ${gguf.name}: ${read.architecture}, ${read.parameters / 1_000_000}M parameters, ${read.quantization}: converted in $seconds s, for texts of up to $tokens tokens with the answer, and checked: ${check.steps.joinToString("; ")}")
                warning?.let { say("$caller: warning: ${gguf.name}: $it") }
                ProgramFiles(files.first(), files.drop(1), tokens)
            }
        } catch (e: ConversionException) {
            throw IllegalStateException("$caller(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
        } finally {
            work.deleteTree()
        }
    }

    private fun makePictures(gguf: Gguf, projector: File, dir: File, pte: File, note: ModelChecks.Target, say: (String) -> Unit, caller: String, force: Boolean): ProgramFiles {
        val work = File(dir.parentFile, ".gguf-${gguf.name}")
        work.deleteTree()
        val began = System.nanoTime()
        try {
            return TaskProgress.track("converting ${gguf.name}", listOf("reading ${gguf.file.name} and ${projector.name}", "export to pte", "check against ${gguf.file.name}")) { step ->
                val (read, made, check) = PicturePrograms.make(gguf, projector, work, File(work, pte.name), note, step, force)
                val warning = check.reason?.let { "its program answers less like the GGUF ($it): expect answers that differ from it" }
                carry(File(work, "source"), dir)
                val files = ConvertedHome.moveInto(work, dir, made.map { it.fileName.toString() })
                val seconds = (System.nanoTime() - began) / 1_000_000 / 1000.0
                record(gguf, "pte", files, "8da8w", PicturePrograms.TOKENS, seconds, warning, projector, tested = !force)
                say("$caller: ${gguf.name}: ${read.architecture} that reads pictures, ${read.parameters / 1_000_000}M parameters, ${read.quantization}: converted in $seconds s and checked: ${check.steps.joinToString("; ")}")
                warning?.let { say("$caller: warning: ${gguf.name}: $it") }
                ProgramFiles(files.first(), files.drop(1), PicturePrograms.TOKENS)
            }
        } catch (e: ConversionException) {
            throw IllegalStateException("$caller(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
        } finally {
            work.deleteTree()
        }
    }

    private data class Attempt(val made: List<Path>, val works: Verification, val check: Verification)

    /** [read] as a program in [bits], and how it did against the weights it is of, which are deleted */
    private fun attempt(gguf: Gguf, read: GgufSource, bits: String, tokens: Int, work: File, pte: File, step: (Int) -> Unit, force: Boolean): Attempt {
        val llm = ModelConversions.pipeline.languageModels
        step(1)
        if (read.architecture in PairPrograms.ARCHITECTURES) {
            val reference = if (force) null else llm.referencePair(read.source)
            val program = llm.exportPair(read.source, File(work, pte.name).toPath(), PairPrograms.WRITTEN, bits)
            File(work, "source").listFiles { f -> f.name.endsWith(".safetensors") }?.forEach { it.delete() }
            if (reference == null) return Attempt(listOf(program.pte) + program.ptd, NOT_TESTED, NOT_TESTED)
            step(3)
            val logits = PairPrograms.Writer(ProgramFiles(program.pte.toFile(), program.ptd.map { it.toFile() }), 0).use { it.read(reference.ids); it.step(reference.written, 0) }
            val said = LlmReference(reference.ids, reference.logits)
            return Attempt(listOf(program.pte) + program.ptd, LanguageModels.works(logits, said), LanguageModels.check(logits, said))
        }
        val pt2 = File(work, "${gguf.name}.pt2")
        llm.exportProgram(read.source, pt2.toPath(), tokens, bits)
        // What the check compares with, now: the weights are twice the GGUF, and gone before the .pte is written
        val reference = if (force) null else llm.reference(read.source)
        File(work, "source").listFiles { f -> f.name.endsWith(".safetensors") }?.forEach { it.delete() }
        step(2)
        val made = llm.lower(pt2.toPath(), File(work, pte.name).toPath())
        pt2.delete()
        if (reference == null) return Attempt(made, NOT_TESTED, NOT_TESTED)
        step(3)
        val logits = ModelConversions.pipeline.loadPte(made.first(), made.drop(1)).use { lastLogits(it, reference.ids) }
        return Attempt(made, LanguageModels.works(logits, reference), LanguageModels.check(logits, reference))
    }

    /** The bits to make a program in after [check] of the one in [bits]; null to leave it at that */
    internal fun instead(bits: String, parameters: Long, check: Verification): String? =
        "8da8w".takeIf { bits == "8da4w" && !check.passed && parameters <= EIGHT_BITS_INSTEAD_UP_TO }

    private fun plainBits(bits: String) = if (bits == "8da8w") "8 bits" else "4 bits"

    /** convertModel of a GGUF, for texts of [asked] tokens with the answer: in [output] (a file or a folder) or in `AMP/models/<type>/<name>` */
    internal fun convert(gguf: Gguf, target: ModelFile, output: File?, asked: Int?, say: (String) -> Unit): ConvertedModel {
        require(gguf.file.isFile) { "convertModel: no GGUF at ${gguf.file.path}" }
        val given = output?.let { ImportedModels.expand(it.path) }
        val out = when {
            given == null -> File(ConvertedHome.homeOf(ModelFolders.amp, ModelConversions.typeOf(target), gguf.name), "${gguf.name}.${target.extension}")
            given.extension.equals(target.extension, ignoreCase = true) -> given
            given.extension.isNotEmpty() && !given.isDirectory -> throw IllegalArgumentException("convertModel: ${given.name} is no .${target.extension} file; give one, or a folder")
            else -> File(given, "${gguf.name}.${target.extension}")
        }.absoluteFile
        if (target == ModelFile.PTE) {
            val kept = pteOf(gguf, "convertModel", say, asked)
            if (given == null) return ConvertedModel(kept.pte, target, listOf(kept.pte) + kept.data, listOf("checked against ${gguf.file.name}"))
            out.parentFile.mkdirs()
            // The program finds its weights by key, so they may be named for the file they go with
            val files = (listOf(kept.pte) + kept.data).mapIndexed { i, f -> f.copyTo(if (i == 0) out else File(out.parentFile, out.nameWithoutExtension + f.name.removePrefix(kept.pte.nameWithoutExtension)), overwrite = true) }
            carry(kept.pte.parentFile, out.parentFile)
            // It says how many tokens the program keeps, which the program doesn't
            ConvertedHome.read(kept.pte)?.let { ConvertedHome.write(out, it.copy(files = files.map(File::getName))) }
            return ConvertedModel(out, target, files, listOf("checked against ${gguf.file.name}"))
        }
        if (target != ModelFile.PROGRAM) return compiled(gguf, target, out, asked ?: PLAIN_TOKENS, say)
        return ConvertedHome.locked(out) {
            if (current(gguf, out)?.let { asked == null || it.options.sequenceLength == asked.toLong() } == true) {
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
                    require(read.architecture !in PairPrograms.ARCHITECTURES) { "convertModel: ${gguf.name} is a ${read.architecture}, of two programs in one: vektor.convert.PTE makes them, there is no .pt2 of it" }
                    step(1)
                    val tokens = ProgramLength.of(gguf.name, asked, ProgramLength.configIn(File(work, "source")))
                    val seconds = llm.exportProgram(read.source, File(work, out.name).toPath(), tokens, bitsOf(read.parameters))
                    carry(File(work, "source"), out.parentFile)
                    ConvertedHome.moveInto(work, out.parentFile, listOf(out.name))
                    record(gguf, "pt2", listOf(out), bitsOf(read.parameters), tokens, seconds, null)
                }
            } catch (e: ConversionException) {
                throw IllegalStateException("convertModel(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
            } finally {
                work.deleteTree()
            }
            say("${gguf.name}: wrote ${out.path}; an ExportedProgram runs on no runtime here, convertModel(\"${gguf.name}\", vektor.convert.PTE) makes the program that does")
            ConvertedModel(out, target, listOf(out), listOf("wrote ${out.name}"))
        }
    }

    /**
     * [gguf] as [target], CoreML or an AOTInductor package, which initModel opens as a text model. They have none of ExecuTorch's
     * kernels, so its program is of standard operators with the weights in float, and keeps nothing between two tokens: each
     * reads the whole text of [tokens] again. The way for a small model; a big one is faster and smaller as a .pte
     */
    private fun compiled(gguf: Gguf, target: ModelFile, out: File, tokens: Int, say: (String) -> Unit): ConvertedModel = ConvertedHome.locked(out) {
        val route = PLAIN + target.word
        if (current(gguf, out, route = route)?.options?.sequenceLength == tokens.toLong()) {
            say("${gguf.name}: kept, not converted: ${out.path}")
            return@locked ConvertedModel(out, target, listOf(out), listOf("kept, not converted"))
        }
        ModelConversions.runtimeMissing(target)?.let { throw IllegalStateException("convertModel(\"${gguf.name}\"): ${target.label} can't be made here, it couldn't be checked: $it") }
        val work = File(out.parentFile, ".gguf-${gguf.name}")
        work.deleteTree()
        val began = System.nanoTime()
        try {
            val check = TaskProgress.track("converting ${gguf.name}", listOf("reading ${gguf.file.name}", "export to pt2", "compile pt2 -> ${target.word}", "check against ${gguf.file.name}")) { step ->
                val llm = ModelConversions.pipeline.languageModels
                step(0)
                val read = llm.unpack(gguf.file.toPath(), File(work, "source").toPath())
                require(read.architecture !in PairPrograms.ARCHITECTURES) { "convertModel: ${gguf.name} is a ${read.architecture}, of two programs in one: only vektor.convert.PTE holds both" }
                require(read.parameters <= EIGHT_BITS_UP_TO) {
                    "convertModel: ${gguf.name} has ${read.parameters / 1_000_000}M parameters; ${target.label} would hold them in float, which is made for up to ${EIGHT_BITS_UP_TO / 1_000_000}M. vektor.convert.PTE keeps them in 4 bits" }
                if (PicturePrograms.projectorOf(gguf.file) != null) say("${gguf.name}: as ${target.label} it is a text model, without its pictures; vektor.convert.PTE has them")
                ProgramLength.of(gguf.name, tokens, ProgramLength.configIn(File(work, "source")))
                step(1)
                val pt2 = File(work, "plain.pt2")
                llm.exportPlain(read.source, pt2.toPath(), tokens)
                val reference = llm.reference(read.source)
                File(work, "source").listFiles { f -> f.name.endsWith(".safetensors") }?.forEach { it.delete() }
                step(2)
                val made = File(work, out.name).toPath()
                val converters = ModelConversions.pipeline.converters
                if (target == ModelFile.COREML) converters.programToCoreML(pt2.toPath(), made) else converters.programToAoti(pt2.toPath(), made)
                pt2.delete()
                step(3)
                val logits = ModelConversions.load(made.toFile()).use { plainLogits(it, reference.ids, tokens) }
                LanguageModels.works(logits, reference).let { if (!it.passed) throw IllegalStateException("convertModel(\"${gguf.name}\"): the converted model is wrong, ${it.reason}; nothing was kept") }
                LanguageModels.check(logits, reference)
            }
            val warning = check.reason?.let { "it answers less like the GGUF ($it): expect answers that differ from it" }
            carry(File(work, "source"), out.parentFile)
            ConvertedHome.moveInto(work, out.parentFile, listOf(out.name))
            val seconds = (System.nanoTime() - began) / 1_000_000 / 1000.0
            record(gguf, target.word, listOf(out), "float32", tokens, seconds, warning, route = route)
            val checks = listOf("wrote ${out.name}, for texts of up to $tokens tokens with the answer") + check.steps + listOfNotNull(warning)
            checks.forEach { say("${gguf.name}: $it") }
            ConvertedModel(out, target, listOf(out), checks)
        } catch (e: ConversionException) {
            throw IllegalStateException("convertModel(\"${gguf.name}\"): ${e.message?.let(::plain)}", e)
        } finally {
            work.deleteTree()
        }
    }

    /** What a [compiled] model gives after the last of [ids]: the text filled up to [tokens], its last token the one of the highest position */
    private fun plainLogits(model: RuntimeModel, ids: LongArray, tokens: Int): FloatArray {
        val inputs = model.inputs.map { spec ->
            val values = LongArray(tokens) { i -> if (i >= ids.size) 0 else if (spec.name == "position_ids") i.toLong() else ids[i] }
            if (spec.dtype == DType.INT32) Tensor.of(IntArray(tokens) { values[it].toInt() }, 1, tokens.toLong()) else Tensor.of(values, 1, tokens.toLong())
        }
        return try {
            val out = model.forward(*inputs.toTypedArray())
            try { out.first().toFloatArray() } finally { out.forEach { it.close() } }
        } finally {
            inputs.forEach { it.close() }
        }
    }

    private fun bitsOf(parameters: Long) = if (parameters <= EIGHT_BITS_UP_TO) "8da8w" else "8da4w"

    /** The record of [made] when it was made of [gguf], and of its [projector], as they are now, by the route of today */
    private fun current(gguf: Gguf, made: File, projector: File? = null, untested: Boolean = false, route: String = if (projector == null) ROUTE else PICTURES): ConvertedHome.Record? {
        val record = ConvertedHome.read(made)?.takeIf { made.exists() && (if (untested) it.route.removeSuffix(UNTESTED) else it.route) == route } ?: return null
        return when (val now = ConvertedHome.staleness(record, gguf.file.parentFile, listOfNotNull(gguf.file, projector).map { it.name }, record.options)) {
            ConvertedHome.Staleness.Current -> record
            is ConvertedHome.Staleness.Touched -> now.record.also { ConvertedHome.write(made, it) }
            is ConvertedHome.Staleness.Changed -> null
        }
    }

    private fun record(gguf: Gguf, target: String, files: List<File>, bits: String, tokens: Int, seconds: Double, warning: String?, projector: File? = null, tested: Boolean = true,
                       route: String = if (projector == null) ROUTE else PICTURES) {
        ConvertedHome.write(files.first(), ConvertedHome.Record(
            target, files.map { it.name }, gguf.file.path, ConvertedHome.stamps(gguf.file.parentFile, listOfNotNull(gguf.file, projector).map { it.name }),
            ConvertedHome.Options(null, "xnnpack", bits, tokens.toLong()), route + (if (tested) "" else UNTESTED), ConvertedHome.now(), seconds, warning))
        ModelFolders.amp.logChange("converted ${gguf.file.path} -> ${files.first().path} ($bits, $tokens tokens) in $seconds s")
    }

    /** What a text model reads beside its program */
    private fun carry(from: File, to: File) {
        to.mkdirs()
        // Of a program that read pictures, when this one doesn't
        File(to, PictureRules.FILE).delete()
        listOf(PictureRules.FILE, "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json").map { File(from, it) }.filter { it.isFile }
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
