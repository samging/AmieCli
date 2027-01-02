package org.example.project.components.terminal.window.controller.modelLoaders

import org.example.project.util.treeFiles
import kotlinx.serialization.Serializable
import modelrt.digest.ImageHints
import kotlinx.serialization.json.Json
import org.example.project.amp.ModelFolders
import vektor.InteractionModel
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modules.hasModule
import org.example.project.components.terminal.window.controller.modules.registeredDir
import org.example.project.components.terminal.window.controller.runtime.TextModels
import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.time.Instant
import java.util.concurrent.CompletableFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import vektor.tensorOf
import vektor.shape
import vektor.count
import vektor.array
import ai.onnxruntime.OnnxJavaType

/** initModel refused a model because it failed its check: [reason] says how */
class ModelCheckFailedException(val model: String, val reason: String, recorded: Boolean) : IllegalStateException(
    "initModel(\"$model\") won't run it: it failed its check, $reason. " +
        (if (recorded) "It failed when it was checked before and its files have not changed since; " else "") +
        "AMP/models/${ModelChecks.FILE} records it. It is checked again once its files change, or with vektor model check $model",
)

/** openModel was given a model that isn't marked as checked, for the reason [why]: it runs no tests, so it doesn't open it */
class ModelNotCheckedException(val model: String, why: String, caller: String = "openModel", checks: String = "initModel") : IllegalStateException(
    "$caller(\"$model\") opens only what is marked as checked in AMP/models/${ModelChecks.FILE}, and $why. $checks(\"$model\") checks it and marks it",
)

/**
 * Every model initModel opens is checked before it is handed over, once for the files it has: it must open, take what
 * it says it takes (zeros in the shapes it declares, a text that fits its kind), answer something that is not NaN,
 * and, as the last step, answer in the background as a listener or a template would ask it. A model that passes is
 * recorded as checked in `AMP/models/checks.json` and opens at once from then on; one that fails is closed, recorded
 * as failed with the reason, and every initModel of it is refused without opening it until its files change (a new
 * build, a new import, its quantized version) or `vektor model check <name>` checks it again.
 *
 * openModel reads that mark and tests nothing: a model that hasn't it is refused ([requireChecked]).
 *
 * What is checked is the model's own files ([Target]): the folder of an intent, text, speech or imported model, or
 * the file a path names. Logs and dot files are left out of its stamp, so asking a model never makes it look changed.
 * Package jars are code, not models, and are not checked.
 */
object ModelChecks {
    const val FILE = "checks.json"

    /** How long the background answer of the last step may take, in seconds (`-Dvektor.check.timeout`) */
    val timeoutSeconds: Long get() = System.getProperty("vektor.check.timeout")?.toLongOrNull()?.takeIf { it > 0 } ?: 60

    /** Where the records are; tests hand in another */
    @Volatile internal var file: () -> File = { File(ModelFolders.amp.root, FILE) }

    /** The model a name means and the files that make it: what a record is kept for */
    data class Target(val name: String, val key: String, val files: File?)

    @Serializable
    data class Record(
        val name: String,
        /** "checked" or "failed" */
        val state: String,
        /** What the model's files were when it was checked */
        val stamp: String,
        val at: String,
        val reason: String? = null,
        /** What the check asked of it and how it answered */
        val steps: List<String> = emptyList(),
        val millis: Long = 0,
        /** The [RULES] it was checked by; a record of before they were counted is 1 */
        val rules: Int = 1,
        /** What initModelOptimized runs of it: the .pte, null for ONNX Runtime; only in a record of its own ([OPTIM]) */
        val program: String? = null,
        /** What the program's files were then */
        val programStamp: String? = null,
    ) {
        val passed: Boolean get() = state == CHECKED
    }

    @Serializable
    private data class Records(val models: Map<String, Record> = emptyMap())

    const val CHECKED = "checked"
    const val FAILED = "failed"

    /** Raised when the check asks models something else: what failed the older one is checked again, what passed stays passed */
    const val RULES = 3

    private val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true }

    /**
     * The model initModel opens for [name], in the order it looks: a package jar (null: not checked), an intent model,
     * a text model, a speech model, an imported one, a path; a name that is none of those (a bundled model) is kept by
     * its name alone
     */
    fun targetOf(name: String): Target? {
        val n = name.trim()
        if (n.endsWith(".jar", ignoreCase = true)) return null
        val files = when {
            hasModule(n) -> registeredDir(n)
            TextModels.has(n) -> TextModels.folder(n)
            ImportedModels.has(n) -> ImportedModels.folder(n)
            // Absolute: a bare left.onnx has no folder to look beside it in
            ImportedModels.looksLikePath(n) -> ImportedModels.expand(n).absoluteFile
            else -> null
        }
        val key = files?.let { runCatching { it.canonicalPath }.getOrDefault(it.absolutePath) } ?: "name:$n"
        // Checked on the GPU for itself: what it does there says nothing of the CPU
        return Target(n, if (Engine.current.gpu && !hasModule(n)) "gpu:$key" else key, files)
    }

    /**
     * [name] for [call], which takes the name of a model: a path is refused, with the File to give in its place, unless a
     * model is really called that. A package jar is a name too, looked for where packages are
     */
    fun nameOnly(name: String, call: String): String {
        val n = name.trim()
        val path = ImportedModels.looksLikePath(n) && !hasModule(n) && !TextModels.has(n) && !ImportedModels.has(n)
        require(!path || n.endsWith(".jar", ignoreCase = true)) { "$call(\"$n\") takes a model's name; a file is given as a File: ${call.fileCall(n)}" }
        return n
    }

    private fun String.fileCall(path: String) = if (this == "adapter") "adapter(name, File(\"$path\"))" else if (this == "convertModel") "convertModel(File(\"$path\"), …)" else "$this(File(\"$path\"))"

    /** What [target]'s files are now: their paths, sizes and times, hashed. Logs, dot files and this file are left out */
    fun stampOf(target: Target): String {
        val files = target.files ?: return "-"
        val parts = when {
            files.isDirectory -> files.treeFiles { it == files || !it.name.startsWith(".") }.filter { counts(it) }.toList()
            files.isFile -> listOf(files) + files.parentFile.listFiles { f -> f != files && f.isFile && f.name.startsWith(files.name) }.orEmpty()
            else -> return "missing"
        }
        val digest = MessageDigest.getInstance("SHA-256")
        parts.map { "${it.relativeToOrSelf(files.takeIf { d -> d.isDirectory } ?: files.parentFile).invariantSeparatorsPath}|${it.length()}|${it.lastModified()}" }
            .sorted().forEach { digest.update((it + "\n").toByteArray()) }
        return digest.digest().joinToString("") { "%02x".format(it) }.take(32)
    }

    private fun counts(file: File): Boolean = !file.name.startsWith(".") && !file.name.endsWith(".log") && file.name != FILE && !file.name.endsWith(".part")

    /** The record of [target], whatever its files are now; null when it was never checked */
    fun recordOf(target: Target): Record? = read().models[target.key]

    /** The record of [target] when it still holds for its files as they are now */
    fun currentRecord(target: Target): Record? = recordOf(target)?.takeIf { (it.passed || it.rules == RULES) && it.stamp == stampOf(target) }

    /** Throws when [target] failed its check and its files are as they were then: initModel doesn't open it */
    fun refuseIfFailed(target: Target) {
        val record = currentRecord(target) ?: return
        if (!record.passed) throw ModelCheckFailedException(target.name, record.reason ?: "for a reason not recorded", recorded = true)
    }

    /** Whether [target] is marked as checked and its files are still the ones that were */
    fun isChecked(target: Target): Boolean = currentRecord(target)?.passed == true

    /** Throws when [target] isn't marked as checked, or its files aren't the ones that were: openModel doesn't open it */
    fun requireChecked(target: Target, caller: String = "openModel", checks: String = "initModel") {
        if (!isChecked(target)) throw ModelNotCheckedException(target.name, whyNot(target), caller, checks)
    }

    internal fun whyNot(target: Target): String = recordOf(target).let { record ->
        when {
            record == null -> "it was never checked here"
            record.stamp != stampOf(target) -> "its files have changed since it was"
            else -> "it failed its check: ${record.reason ?: "for a reason not recorded"}"
        }
    }

    /** The key prefix of what initModelOptimized made of a model: its [Record.program], in place of digesting and planning it again */
    internal const val OPTIM = "optim:"

    /** Marks [target] as what initModelOptimized opened, running [program], its .pte and the .ptd files; none is ONNX Runtime, for [reason] */
    internal fun optimized(target: Target, program: List<File>, reason: String? = null) = record(target, Record(
        target.name, CHECKED, stampOf(target), Instant.now().toString(), reason, rules = RULES,
        program = program.firstOrNull()?.absolutePath, programStamp = stampOf(program).takeIf { program.isNotEmpty() }))

    internal fun stampOf(files: List<File>): String = files.joinToString("-") { stampOf(Target(it.name, "", it)) }

    /**
     * [model], opened for [target], once it is known to pass: at once when it passed for these files, else after the
     * check, which is recorded. A model that fails is closed and [ModelCheckFailedException] thrown. [say] hears the first pass.
     * [before] is a check of the caller's own, run first and recorded with the rest (initModelOptimized compares a converted
     * model with its source there): its steps go to the list, it returns the reason it failed, null when it passed
     */
    fun checked(target: Target, model: InteractionModel, say: (String) -> Unit, before: ((MutableList<String>) -> String?)? = null): InteractionModel {
        val stamp = stampOf(target)
        if (recordOf(target)?.takeIf { it.stamp == stamp }?.passed == true) return model
        val started = System.nanoTime()
        val steps = ArrayList<String>()
        val reason = try {
            before?.invoke(steps) ?: probe(model, steps)
        } catch (e: Throwable) {
            if (e is VirtualMachineError && e !is OutOfMemoryError) throw e
            "the check stopped: ${e.message ?: e.javaClass.simpleName}"
        }
        val millis = (System.nanoTime() - started) / 1_000_000
        // The stamp of before the check: a file the model wrote while it answered doesn't make the record a stale one
        record(target, Record(target.name, if (reason == null) CHECKED else FAILED, stamp, Instant.now().toString(), reason, steps, millis, RULES))
        if (reason != null) {
            runCatching { model.close() }
            throw ModelCheckFailedException(target.name, reason, recorded = false)
        }
        say("initModel: ${target.name} passed its check in $millis ms (${steps.joinToString("; ")}); recorded as checked in AMP/models/$FILE")
        return model
    }

    /** Records that [target] failed with [reason], as its files are now: what a check that ran elsewhere found */
    fun failed(target: Target, reason: String, steps: List<String> = emptyList()) =
        record(target, Record(target.name, FAILED, stampOf(target), Instant.now().toString(), reason, steps, rules = RULES))

    /** Forgets [target]'s record, so the next initModel checks it again; whether there was one */
    fun forget(target: Target): Boolean = update { it - target.key }.let { (before, _) -> target.key in before }

    /**
     * What the check asks of [model], each step written to [steps]; null when it passed, else the reason. The steps:
     * it says how it is; zeros in the shapes it declares, open sizes filled as its kind needs ([openSizes]); a text of
     * its kind; and last, an answer in the background within [timeoutSeconds]
     */
    internal fun probe(model: InteractionModel, steps: MutableList<String>): String? {
        runCatching { model.getStatus() }.onFailure { return "it can't say how it is: ${it.message}" }
        // A pair answers nothing in one run: it is asked as a script wires it, an encoding and one decoder step
        if (model.can("encoder") && model.can("decoder")) return probePair(model, steps)

        val inputs = runCatching { model.inputs }.getOrDefault(emptyList())
        val images = imageHints(model)
        var feeds = zeroFeeds(inputs, images)
        if (feeds != null) {
            val out = try {
                model.run(feeds)
            } catch (e: Exception) {
                // An image size no file says is a guess: the other usual ones are tried before the model is refused
                val other = if (images.sized || inputs.none { opensImageSize(it) }) null else OTHER_SIDES.firstNotNullOfOrNull { side ->
                    zeroFeeds(inputs, images, side)?.let { f -> runCatching { f to model.run(f) }.getOrNull() }
                }
                other?.let { (taken, gave) -> feeds = taken; gave } ?: return "it refused zeros in the shapes it declares (${feeds.orEmpty().entries.joinToString { (n, t) -> "$n ${(t as OnnxTensor).shape}" }}, open sizes filled): ${e.message}"
            }
            if (out.isEmpty()) return "it gave nothing for the inputs it declares"
            out.entries.firstOrNull { !finite(it.value) }?.let { (name, _) ->
                // Token ids of zeros are padding, a text of no words: it is asked again with ids that are words
                val words = wordFeeds(feeds.orEmpty())
                val again = words?.let { w -> runCatching { model.run(w) }.getOrNull() }
                if (again == null || again.values.any { !finite(it) }) return "its output \"$name\" is NaN or infinite on zeros"
                feeds = words
                steps += "zeros are padding to it, token ids of words are fine"
            }
            steps += "takes ${feeds.orEmpty().entries.joinToString { (n, t) -> "$n ${(t as OnnxTensor).shape}" }}, gives ${out.entries.joinToString { "${it.key} ${it.value.shape}" }}"
        }

        val text = probeText(model, inputs)
        val answers = try {
            model.inference(text)
        } catch (e: Exception) {
            // A model that runs on tensors and takes no text passed with its tensors
            if (feeds != null && (e is IllegalArgumentException || e is UnsupportedOperationException)) null
            else return "it failed on ${describe(text)}: ${e.message ?: e.javaClass.simpleName}"
        }
        if (answers != null) {
            if (answers.isEmpty() && !model.can("hear")) return "it answered nothing to ${describe(text)}"
            if (answers.any { it.contains("NaN") }) return "it answered NaN to ${describe(text)}: ${answers.take(3)}"
            steps += "answered ${describe(text)} with ${answers.firstOrNull()?.take(40) ?: "nothing (silence)"}"
        } else steps += "takes tensors, not text"

        // Last: in the background, as a listener, a template or ortAsync asks it
        val timeout = TimeUnit.SECONDS.toMillis(timeoutSeconds)
        val started = System.nanoTime()
        if (answers != null) {
            val job = model.inBackground(text)
            val got = try {
                job.await(timeout)
            } catch (e: Exception) {
                return "in the background it failed: ${e.message ?: e.javaClass.simpleName}"
            }
            if (got == null) {
                job.cancel()
                return "it gave no answer in the background within $timeoutSeconds s"
            }
        } else {
            val run = CompletableFuture.supplyAsync { model.run(feeds!!) }
            try {
                run.get(timeout, TimeUnit.MILLISECONDS)
            } catch (e: TimeoutException) {
                run.cancel(true)
                return "it gave no answer in the background within $timeoutSeconds s"
            } catch (e: Exception) {
                return "in the background it failed: ${(e.cause ?: e).message}"
            }
        }
        steps += "answered in the background in ${(System.nanoTime() - started) / 1_000_000} ms"
        return null
    }

    /**
     * An encoder and decoder pair, asked as a script wires it: an input of the encoder's kind (a text, a second of
     * silence for audio, a white image), then one step of the decoder from its start tokens, whose logits must be finite
     */
    private fun probePair(model: InteractionModel, steps: MutableList<String>): String? {
        val (what, encoded) = try {
            when {
                model.can("audio") -> "a second of silence" to model.encode(silence())
                model.can("image") -> "a white image" to model.encode(whiteImage())
                else -> describe(PAIR_TEXT) to model.encode(PAIR_TEXT)
            }
        } catch (e: Exception) {
            return "its encoder failed: ${e.message ?: e.javaClass.simpleName}"
        }
        val ids = model.startTokens(encoded).takeIf { it.isNotEmpty() }
            ?: return "it names no token its decoder starts from (decoder_start_token_id, bos_token_id)"
        val out = try {
            model.decoder.run(model.decoderFeeds(encoded, ids))
        } catch (e: Exception) {
            return "its decoder failed on its start tokens: ${e.message ?: e.javaClass.simpleName}"
        }
        val logits = out["logits"] ?: out.values.firstOrNull() ?: return "its decoder gave nothing"
        if (!finite(logits)) return "its decoder's logits are NaN or infinite"
        steps += "encoded $what, its decoder took ${ids.size} start token(s) and gave logits ${logits.shape}"
        return null
    }

    private const val PAIR_TEXT = "translate English to German: The house is wonderful."

    /** A white image, 384 pixels square: what an image encoder is asked (its preprocessor resizes it) */
    private fun whiteImage(): File {
        val file = File(ModelFolders.amp.amp, "cache/checks/white.png")
        if (file.isFile) return file
        file.parentFile.mkdirs()
        val image = java.awt.image.BufferedImage(384, 384, java.awt.image.BufferedImage.TYPE_INT_RGB)
        image.createGraphics().apply { color = java.awt.Color.WHITE; fillRect(0, 0, 384, 384); dispose() }
        javax.imageio.ImageIO.write(image, "png", file)
        return file
    }

    /**
     * An input for every input the model declares, one row of each: zeros (ones for a mask, a speed or a scale) in its declared shape, the
     * sizes it leaves open filled as [openSizes] says. Null when one is of a type a probe can't make (a string, a bool)
     * or would be over [MAX_PROBE] values.
     */
    internal fun zeroFeeds(inputs: List<TensorSpec>, images: ImageHints, side: Long = ImageHints.DEFAULT_SIDE): Map<String, Any>? {
        if (inputs.isEmpty()) return null
        val image = inputs.any { it.shape?.size == 4 }
        return inputs.associate { spec ->
            val dims = openSizes(spec.name, spec.shape ?: return null, image, images, side)
            val count = dims.fold(1L) { a, b -> a * b }
            if (count > MAX_PROBE) return null
            // Ones for a mask, and for a factor a model divides by (a TTS's speed, a length scale): zero would be no answer
            val one = spec.name.lowercase().let { n -> "mask" in n || "speed" in n || "scale" in n }
            val n = count.toInt()
            spec.name to when (spec.type) {
                // float16 and bfloat16 too: zeros as floats, which the model converts to the type it declares
                "float32", "float16", "bfloat16" -> tensorOf(FloatArray(n) { if (one) 1f else 0f }, *dims)
                "int64" -> tensorOf(LongArray(n) { if (one) 1L else 0L }, *dims)
                "int32" -> tensorOf(IntArray(n) { if (one) 1 else 0 }, *dims)
                "uint8", "int8" -> OrtFeeds.tensor(ByteArray(n) { if (one) 1 else 0 }, dims, if (spec.type == "uint8") OnnxJavaType.UINT8 else OnnxJavaType.INT8)
                else -> return null
            }
        }
    }

    /** [feeds] with the token ids 1 to 5 over and over in place of zeros; null when none of them are token ids */
    private fun wordFeeds(feeds: Map<String, Any>): Map<String, Any>? = feeds.entries.firstOrNull { it.key.substringBefore(':') == "input_ids" }?.let { (name, zeros) ->
        val ids = zeros as OnnxTensor
        feeds + (name to tensorOf(LongArray(ids.count) { 1L + it % 5 }, *ids.info.shape))
    }

    /**
     * [shape] with its open sizes (-1) filled for a probe: the batch 1; an image's ([1, 3, H, W] or [1, H, W, 3]) channels
     * and sides what [images] read from the model's weights and configs, else 3 and [side], 224 (a multiple of the 14, 16
     * and 32 pixels ViT, DINO, YOLO and DETR cut an image into), and so a mask
     * beside an image ([1, H, W]); a decoder's KV cache (past_key_values.*) 0 past tokens; a sound's samples ([1, samples]: input_values, audio, waveform) 16000, a second; any
     * other length 16 (tokens, frames)
     */
    internal fun openSizes(
        name: String, shape: List<Long>, image: Boolean = shape.size == 4, images: ImageHints = ImageHints.NONE, side: Long = ImageHints.DEFAULT_SIDE,
    ): LongArray {
        val lower = name.lowercase()
        val sound = shape.size == 2 && listOf("input_values", "audio", "waveform", "wav", "speech").any { it in lower }
        // A decoder's KV cache (past_key_values.0.key [batch, heads, past, head size]) starts empty: no past tokens
        val past = lower.startsWith("past")
        if (shape.size == 4 && !past) return images.fill(name, shape, side = side).toLongArray()
        return LongArray(shape.size) { i ->
            val d = shape[i]
            when {
                d > 0 -> d
                // Where each token stands, in a list of its own: as many as there are tokens
                shape.size == 1 && "position" in lower -> 16L
                i == 0 -> 1L
                past -> 0L
                shape.size == 3 && image && "mask" in lower -> images.sizeOf(name)?.let { if (i == 1) it.first else it.second } ?: side
                sound -> 16_000L
                else -> 16L
            }
        }
    }

    /** What the ONNX file of [model] and the configs beside it say of its images; nothing for a model of another kind */
    internal fun imageHints(model: InteractionModel): ImageHints {
        val path = (runCatching { model.getStatus() }.getOrNull() as? Map<*, *>)?.get("path") as? String ?: return ImageHints.NONE
        return if (path.endsWith(".onnx", ignoreCase = true)) runCatching { ImageHints.of(File(path).toPath()) }.getOrDefault(ImageHints.NONE) else ImageHints.NONE
    }

    private fun opensImageSize(spec: TensorSpec): Boolean = spec.shape?.let { it.size == 4 && it.drop(1).any { d -> d <= 0 } } == true && !spec.name.lowercase().startsWith("past")

    private fun finite(tensor: OnnxTensor): Boolean = when (val data = tensor.array()) {
        is FloatArray -> data.all { it.isFinite() }
        is DoubleArray -> data.all { it.isFinite() }
        else -> true
    }

    /** A text the model's kind takes: a short chat for a text model, a silent wav for whisper, numbers for a vector model */
    internal fun probeText(model: InteractionModel, inputs: List<TensorSpec>): String {
        if (model.can("generate")) return """{"messages":[{"role":"user","content":"Say ok."}],"max_tokens":4}"""
        if (model.can("hear")) return silence().path
        if (model.can("speak")) return "ok"
        val vector = inputs.singleOrNull()?.takeIf { it.type == "float32" }?.shape?.takeIf { it.size == 2 }?.last()?.takeIf { it in 1..MAX_TEXT_VALUES }
        if (vector != null) return List(vector.toInt()) { "0" }.joinToString(" ")
        // Any model's mask will do: it is read as the model's own
        if (model.can("find")) return "Is this on?\nHello, this is on."
        return if (model.can("fill")) "hello, is [MASK] on?" else "hello, is this on?"
    }

    private fun describe(text: String): String = when {
        text.startsWith("{") -> "a short chat"
        text.endsWith(".wav") -> "a second of silence"
        text.all { it == '0' || it == ' ' } -> "${text.count { it == '0' }} zeros"
        else -> "\"$text\""
    }

    /** A second of silence, 16 kHz mono 16-bit: what whisper is asked */
    private fun silence(): File {
        val file = File(ModelFolders.amp.amp, "cache/checks/silence.wav")
        if (file.isFile) return file
        file.parentFile.mkdirs()
        val samples = 16_000
        val data = samples * 2
        val header = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray()); putInt(36 + data); put("WAVE".toByteArray())
            put("fmt ".toByteArray()); putInt(16); putShort(1); putShort(1); putInt(16_000); putInt(32_000); putShort(2); putShort(16)
            put("data".toByteArray()); putInt(data)
        }
        file.writeBytes(header.array() + ByteArray(data))
        return file
    }

    /** Image sides tried when 224 is refused and no config says one: MobileViT's, ViT's and CLIP's larger ones, YOLO's */
    internal val OTHER_SIDES = listOf(256L, 384L, 512L, 640L)

    private const val MAX_PROBE = 16L * 1024 * 1024
    private const val MAX_TEXT_VALUES = 4096L

    // The records file: read whole, written whole through a .part and a move, one writer at a time

    private val lock = Any()

    private fun read(): Records = synchronized(lock) {
        val f = file()
        if (!f.isFile) return Records()
        runCatching { json.decodeFromString(Records.serializer(), f.readText()) }.getOrElse { Records() }
    }

    private fun record(target: Target, record: Record) {
        update { it + (target.key to record) }
    }

    private fun update(change: (Map<String, Record>) -> Map<String, Record>): Pair<Map<String, Record>, Map<String, Record>> = synchronized(lock) {
        val before = read().models
        val after = change(before)
        val f = file()
        f.parentFile.mkdirs()
        val part = File(f.path + ".part")
        part.writeText(json.encodeToString(Records.serializer(), Records(after)))
        try {
            Files.move(part.toPath(), f.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
        } catch (_: AtomicMoveNotSupportedException) {
            Files.move(part.toPath(), f.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
        before to after
    }
}
