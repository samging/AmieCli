package org.example.project.components.terminal.conversion

import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import modelrt.LanguageModels
import modelrt.LlmSource
import modelrt.convert.ConversionException
import modelrt.runtime.MlxRuntime
import modelrt.runtime.Model
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.util.deleteTree
import java.io.File

/**
 * Text models on ExecuTorch with the GPU of a Mac with Apple silicon, by its MLX backend: what initModelOptimized opens where the
 * GPU was asked for (`withInterpreter("--gpu") { }`).
 *
 * ```
 * GGUF, or the Hugging Face weights of a text model ──llm2mlx──▶ AMP/models/mlx/<name>/<name>.pte, with its tokenizer
 * ```
 * A program of its own, beside the one for the CPU (`ptdPte`): neither runs on the other. It is made once and checked against the
 * weights in float32, as that one is. Its keys and values are not in it, so one program serves any sequenceLength.
 *
 * Everything that isn't such a Mac has [whyNot], and a model MLX can't run is [NotOnMlx]: the one who opens it says so and takes the CPU
 */
internal object MlxPrograms {
    /** How a program is made now: one made another way is made again */
    const val ROUTE = "pte for MLX (llm2mlx 1: keys and values beside the program, 8w embeddings and head)"

    /** This model stays on the CPU, for [why] */
    class NotOnMlx(val why: String) : RuntimeException(why)

    /** Why MLX can't run here: another system or an Intel Mac, or its environment isn't installed. Null when it can */
    fun whyNot(): String? = MlxRuntime.unavailable(ModelConversions.runners.layout)

    private val runtime: MlxRuntime get() = ModelConversions.runners.mlx

    fun folderOf(name: String): File = ConvertedHome.homeOf(ModelFolders.amp, ModelFolders.ModelType.MLX, name)
    fun fileOf(name: String): File = File(folderOf(name), "$name.pte")

    /** What a program is made of: [said] in its record, with the [files] whose change makes it again, read into a folder by [read] */
    class Origin(val name: String, val said: String, val files: List<File>, val read: (File) -> Weights) {
        class Weights(val source: LlmSource, val parameters: Long, val kind: String)
    }

    fun of(gguf: Gguf): Origin {
        if (PicturePrograms.projectorOf(gguf.file) != null) throw NotOnMlx("it reads pictures, which its program for MLX can't")
        return Origin(gguf.name, gguf.file.path, listOf(gguf.file)) { folder ->
            val read = ModelConversions.pipeline.languageModels.unpack(gguf.file.toPath(), folder.toPath())
            if (read.architecture in PairPrograms.ARCHITECTURES) throw NotOnMlx("a ${read.architecture} is two programs in one, which MLX has none of")
            Origin.Weights(read.source, read.parameters, "${read.architecture}, ${read.parameters / 1_000_000}M parameters, ${read.quantization}")
        }
    }

    /** The text model [name], from the weights at [repo] on the Hub */
    fun of(name: String, repo: String): Origin = Origin(name, "hf:$repo", emptyList()) {
        val source = ModelConversions.pipeline.languageModels.download(repo)
        val folder = source.path.toFile()
        val config = ProgramLength.configIn(folder)
        val wide = listOf("dtype", "torch_dtype").any { config[it]?.jsonPrimitive?.contentOrNull == "float32" }
        val parameters = folder.listFiles { f -> f.name.endsWith(".safetensors") }.orEmpty().sumOf { it.length() } / (if (wide) 4 else 2)
        Origin.Weights(source, parameters, "${parameters / 1_000_000}M parameters")
    }

    /** The program of [origin], made when there is none of it as it is now; its tokens are [asked], or as many as this machine has room for */
    fun pteOf(origin: Origin, caller: String, say: (String) -> Unit, asked: Int?, force: Boolean): ProgramFiles {
        val dir = folderOf(origin.name)
        val pte = File(dir, "${origin.name}.pte")
        return ConvertedHome.locked(pte) {
            val note = ModelChecks.Target("${origin.name} (pte for MLX)", "mlx-failed:${origin.said}|$ROUTE", origin.files.firstOrNull())
            current(origin, pte, force)?.let { record ->
                say("$caller: ${origin.name}: AMP/models/mlx/${origin.name}/${pte.name}, converted ${record.convertedAt.take(10)} from ${origin.said.substringAfterLast(File.separatorChar)}: not converted again")
                record.warning?.let { say("$caller: warning: ${origin.name}: $it") }
                return@locked ProgramFiles(pte, emptyList(), ProgramLength.of(origin.name, asked, ProgramLength.configIn(dir)))
            }
            if (!force) ModelChecks.currentRecord(note)?.takeIf { !it.passed }?.let { throw NotOnMlx("its program for MLX failed on ${it.at.take(10)}: ${it.reason}") }
            make(origin, dir, pte, note, caller, say, asked, force)
        }
    }

    private fun make(origin: Origin, dir: File, pte: File, note: ModelChecks.Target, caller: String, say: (String) -> Unit, asked: Int?, force: Boolean): ProgramFiles {
        val name = origin.name
        val work = File(dir.parentFile, ".mlx-$name")
        work.deleteTree()
        val began = System.nanoTime()
        fun failed(why: String): Nothing {
            ModelChecks.failed(note, why)
            throw NotOnMlx(why)
        }
        try {
            return TaskProgress.track("converting $name for the GPU", listOf("reading ${origin.said.substringAfterLast('/')}", "export to pte for MLX", "check against the original")) { step ->
                val llm = ModelConversions.pipeline.languageModels
                step(0)
                val read = origin.read(File(work, "source"))
                val config = ProgramLength.configIn(read.source.path.toFile())
                val tokens = ProgramLength.of(name, asked, config)
                val reference = if (force) null else llm.reference(read.source)
                // An M1 or M2 computes in float16 itself and not in bfloat16
                val dtype = if (runtime.device.bfloat16) "bf16" else "fp16"
                var bits = if (read.parameters <= GgufPrograms.EIGHT_BITS_UP_TO) "8w" else "4w"
                val made = File(work, pte.name)
                while (true) {
                    step(1)
                    try {
                        llm.exportMlx(read.source, made.toPath(), ProgramLength.DEFAULT, bits, dtype)
                    } catch (e: ConversionException) {
                        failed(GgufPrograms.plain(e.message.orEmpty()))
                    }
                    step(2)
                    if (reference == null) break
                    val logits = runtime.load(made.toPath()).use { GgufPrograms.lastLogits(it, reference.ids) }
                    val works = LanguageModels.works(logits, reference)
                    val check = LanguageModels.check(logits, reference)
                    if (!check.passed && bits == "4w" && read.parameters <= GgufPrograms.EIGHT_BITS_INSTEAD_UP_TO) {
                        say("$caller: $name: in 4 bits ${check.reason}; made again in 8 bits, which takes about twice the memory")
                        bits = "8w"
                        continue
                    }
                    if (!works.passed) failed("its program for MLX is broken: ${works.reason}")
                    return@track kept(origin, read, work, dir, made, bits, dtype, tokens, began, check.steps, check.reason?.let { "its program answers less like the original ($it): expect answers that differ from it" }, "", caller, say)
                }
                kept(origin, read, work, dir, made, bits, dtype, tokens, began, listOf("not tested"), null, GgufPrograms.UNTESTED, caller, say)
            }
        } catch (e: ConversionException) {
            // Its weights can't be read, or there is no room for them: the CPU's program would end the same
            throw IllegalStateException("$caller(\"$name\"): ${GgufPrograms.plain(e.message.orEmpty())}", e)
        } finally {
            work.deleteTree()
        }
    }

    private fun kept(
        origin: Origin, read: Origin.Weights, work: File, dir: File, made: File, bits: String, dtype: String, tokens: Int, began: Long,
        steps: List<String>, warning: String?, untested: String, caller: String, say: (String) -> Unit,
    ): ProgramFiles {
        GgufPrograms.carry(read.source.path.toFile(), dir)
        val pte = ConvertedHome.moveInto(work, dir, listOf(made.name)).single()
        val seconds = (System.nanoTime() - began) / 1_000_000 / 1000.0
        ConvertedHome.write(pte, ConvertedHome.Record(
            "pte", listOf(pte.name), origin.said, origin.files.flatMap { ConvertedHome.stamps(it.absoluteFile.parentFile, listOf(it.name)) },
            ConvertedHome.Options(null, "mlx", "$bits $dtype", ProgramLength.DEFAULT.toLong()), ROUTE + untested, ConvertedHome.now(), seconds, warning))
        ModelFolders.amp.logChange("converted ${origin.said} -> ${pte.path} (MLX, $bits, $dtype) in $seconds s")
        say("$caller: ${origin.name}: ${read.kind}: converted for MLX in $seconds s, and checked: ${steps.joinToString("; ")}")
        warning?.let { say("$caller: warning: ${origin.name}: $it") }
        return ProgramFiles(pte, emptyList(), tokens)
    }

    /** The record of [pte] when it was made of [origin] as it is now, by the route of today */
    private fun current(origin: Origin, pte: File, untested: Boolean): ConvertedHome.Record? {
        val record = ConvertedHome.read(pte)?.takeIf { pte.isFile && it.source == origin.said && (if (untested) it.route.removeSuffix(GgufPrograms.UNTESTED) else it.route) == ROUTE } ?: return null
        val file = origin.files.firstOrNull() ?: return record
        return when (val now = ConvertedHome.staleness(record, file.absoluteFile.parentFile, listOf(file.name), record.options)) {
            ConvertedHome.Staleness.Current -> record
            is ConvertedHome.Staleness.Touched -> now.record.also { ConvertedHome.write(pte, it) }
            is ConvertedHome.Staleness.Changed -> null
        }
    }

    /** The program in [files] on the GPU, keeping the tokens it says */
    fun open(files: ProgramFiles): Model = runtime.load(files.pte.toPath(), files.tokens)

    /** What getStatus() says of how it runs */
    fun details(): Map<String, Any> = runtime.device.let { mapOf("backend" to "mlx", "gpu" to it.chip, "neural accelerators" to it.neuralAccelerators) }

    /** Whether a text model opened by [bounded] or not is to go on the GPU here; when the GPU is asked for and can't be had, [say] hears why */
    fun wanted(name: String, caller: String, bounded: Boolean, say: (String) -> Unit): Boolean {
        if (!Engine.current.gpu) return false
        val why = if (bounded) "a bounded model has its weights in a file, which the GPU can't read them from" else whyNot() ?: return true
        say("$caller: $name runs on the CPU, --gpu or not: $why")
        return false
    }
}
