package org.example.project.components.terminal.window.controller.modelLoaders

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.TensorSpec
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

/** initMod refused a model because it failed its check: [reason] says how */
class ModelCheckFailedException(val model: String, val reason: String, recorded: Boolean) : IllegalStateException(
    "initMod(\"$model\") won't run it: it failed its check, $reason. " +
        (if (recorded) "It failed when it was checked before and its files have not changed since; " else "") +
        "AMP/models/${ModelChecks.FILE} records it. It is checked again once its files change, or with amie model check $model",
)

/**
 * Every model initMod opens is checked before it is handed over, once for the files it has: it must open, take what
 * it says it takes (zeros in the shapes it declares, a text that fits its kind), answer something that is not NaN,
 * and, as the last step, answer in the background as a listener or a template would ask it. A model that passes is
 * recorded as checked in `AMP/models/checks.json` and opens at once from then on; one that fails is closed, recorded
 * as failed with the reason, and every initMod of it is refused without opening it until its files change (a new
 * build, a new import, its quantized version) or `amie model check <name>` checks it again.
 *
 * What is checked is the model's own files ([Target]): the folder of an intent, text, speech or imported model, or
 * the file a path names. Logs and dot files are left out of its stamp, so asking a model never makes it look changed.
 * Package jars are code, not models, and are not checked.
 */
object ModelChecks {
    const val FILE = "checks.json"

    /** How long the background answer of the last step may take, in seconds (`-Damie.check.timeout`) */
    val timeoutSeconds: Long get() = System.getProperty("amie.check.timeout")?.toLongOrNull()?.takeIf { it > 0 } ?: 60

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
    ) {
        val passed: Boolean get() = state == CHECKED
    }

    @Serializable
    private data class Records(val models: Map<String, Record> = emptyMap())

    const val CHECKED = "checked"
    const val FAILED = "failed"

    private val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true }

    /**
     * The model initMod opens for [name], in the order it looks: a package jar (null: not checked), an intent model,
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
            ImportedModels.looksLikePath(n) -> ImportedModels.expand(n)
            else -> null
        }
        val key = files?.let { runCatching { it.canonicalPath }.getOrDefault(it.absolutePath) } ?: "name:$n"
        return Target(n, key, files)
    }

    /** What [target]'s files are now: their paths, sizes and times, hashed. Logs, dot files and this file are left out */
    fun stampOf(target: Target): String {
        val files = target.files ?: return "-"
        val parts = when {
            files.isDirectory -> files.walkTopDown().onEnter { it == files || !it.name.startsWith(".") }.filter { it.isFile && counts(it) }.toList()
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
    fun currentRecord(target: Target): Record? = recordOf(target)?.takeIf { it.stamp == stampOf(target) }

    /** Throws when [target] failed its check and its files are as they were then: initMod doesn't open it */
    fun refuseIfFailed(target: Target) {
        val record = currentRecord(target) ?: return
        if (!record.passed) throw ModelCheckFailedException(target.name, record.reason ?: "for a reason not recorded", recorded = true)
    }

    /**
     * [model], opened for [target], once it is known to pass: at once when it passed for these files, else after the
     * check, which is recorded. A model that fails is closed and [ModelCheckFailedException] thrown. [say] hears the first pass.
     * [before] is a check of the caller's own, run first and recorded with the rest (initModOptim compares a converted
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
        record(target, Record(target.name, if (reason == null) CHECKED else FAILED, stamp, Instant.now().toString(), reason, steps, millis))
        if (reason != null) {
            runCatching { model.close() }
            throw ModelCheckFailedException(target.name, reason, recorded = false)
        }
        say("initMod: ${target.name} passed its check in $millis ms (${steps.joinToString("; ")}); recorded as checked in AMP/models/$FILE")
        return model
    }

    /** Records that [target] failed with [reason], as its files are now: what a check that ran elsewhere found */
    fun failed(target: Target, reason: String, steps: List<String> = emptyList()) =
        record(target, Record(target.name, FAILED, stampOf(target), Instant.now().toString(), reason, steps))

    /** Forgets [target]'s record, so the next initMod checks it again; whether there was one */
    fun forget(target: Target): Boolean = update { it - target.key }.let { (before, _) -> target.key in before }

    /**
     * What the check asks of [model], each step written to [steps]; null when it passed, else the reason. The steps:
     * it says how it is; zeros in the shapes it declares (when every input is a float32 with known sizes); a text of
     * its kind; and last, an answer in the background within [timeoutSeconds]
     */
    internal fun probe(model: InteractionModel, steps: MutableList<String>): String? {
        runCatching { model.getStatus() }.onFailure { return "it can't say how it is: ${it.message}" }

        val inputs = runCatching { model.inputs }.getOrDefault(emptyList())
        val feeds = zeroFeeds(inputs)
        if (feeds != null) {
            val out = try {
                model.run(feeds)
            } catch (e: Exception) {
                return "it refused zeros in the shapes it declares (${inputs.joinToString { "${it.name} ${it.shape}" }}): ${e.message}"
            }
            if (out.isEmpty()) return "it gave nothing for the inputs it declares"
            out.forEach { (name, tensor) -> if (!finite(tensor)) return "its output \"$name\" is NaN or infinite on zeros" }
            steps += "takes ${inputs.joinToString { "${it.name} ${it.shape}" }}, gives ${out.entries.joinToString { "${it.key} ${it.value.shape}" }}"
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

    /** Zeros for every input, one row of each: null unless every input is float32 with sizes known past the batch */
    private fun zeroFeeds(inputs: List<TensorSpec>): Map<String, Any>? {
        if (inputs.isEmpty() || inputs.any { it.type != "float32" }) return null
        return inputs.associate { spec ->
            val shape = spec.shape ?: return null
            val dims = shape.mapIndexed { i, d -> if (i == 0 && d <= 0) 1L else d }
            if (dims.any { it <= 0 }) return null
            val count = dims.fold(1L) { a, b -> a * b }
            if (count > MAX_PROBE) return null
            spec.name to Tensor.of(FloatArray(count.toInt()), *dims.toLongArray())
        }
    }

    private fun finite(tensor: Tensor): Boolean = when (val data = tensor.data) {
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
        return "hello, is this on?"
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
