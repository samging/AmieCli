package org.example.project.components.terminal.conversion

import org.example.project.util.deleteTree
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import modelrt.convert.MergedOnnx
import org.example.project.components.terminal.initModelOptimized.InitModelOptimized
import org.example.project.components.terminal.initModelOptimized.Optimized
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.time.Instant

/**
 * ONNX models merged into one, only when initModelOptimized runs them (an 8-bit one on ONNX Runtime, where it keeps it): each model first, then the merged one, which is made
 * in a folder of its own and put in place once it passed. `<output>.json` beside it records the merge, each model
 * under a key of its own:
 *
 * ```
 * { "merged": { "file", "sha256", "createdAt", "how", "nodes", "inputs", "outputs", "initModelOptimized" },
 *   "models": { "<key>": { "file", "sha256", "bytes", "initModelOptimized", "order", "prefix", "nodes": { "first", "count" },
 *                          "inputs": { "<name>": { "name", "type", "from": { "model", "output" } } }, "outputs": ..., "models",
 *                          "debugParams": { "one": [] }, "checkRules": {} } } }
 * ```
 * The last two are for a person to fill in: [MergeDebug] and [MergeRules] say with what. They stay when it is merged again.
 * `name` is what an input or output is called in the merged model, null for one that joins two models. A model that
 * was merged itself brings its own record's `models`.
 */
object OnnxMerges {
    /** How initModelOptimized ran a model: on [runtime], or not at all for [problem] */
    class Ran(val runtime: String, val problem: String? = null)

    /** A model to merge: [file], and the [name] it was asked for by */
    data class Part(val name: String, val file: File)

    data class How(val connect: List<Pair<String, String>> = emptyList(), val parallel: Boolean = false, val shareInputs: Boolean = false, val overwrite: Boolean = false)

    data class Done(val model: File, val record: File, val merged: MergedOnnx)

    /** Nothing was merged, or the merged model wasn't kept: the message says why */
    class Refused(message: String) : IllegalStateException(message)

    private val json = Json { prettyPrint = true }

    /**
     * [parts] merged at [output] with its record. [optim] says why a model doesn't run on ExecuTorch, null when it does;
     * [join] merges. Tests hand in others
     */
    fun merge(
        parts: List<Part>, output: File, how: How = How(), say: (String) -> Unit = {},
        optim: (File) -> Ran = { file -> initModelOptimized(file, say) },
        join: (List<Path>, Path, How, List<String>) -> MergedOnnx = { models, out, h, keys ->
            ModelConversions.pipeline.converters.mergeOnnx(models, out, h.connect, h.parallel, h.shareInputs, false, keys)
        },
    ): Done {
        val model = output.absoluteFile
        val record = recordOf(model)
        val data = File(model.path + "_data")
        val sources = parts.map { it.file.canonicalFile }
        listOf(model, record, data).firstOrNull { it.canonicalFile in sources }?.let { throw Refused("Not merged: $it is one of the models to merge") }
        val taken = listOf(model, record, data).filter { it.exists() }
        if (taken.isNotEmpty() && !how.overwrite) throw Refused("Not merged: ${taken.joinToString()} exists already")

        // The same file twice (two branches of one model) is tried once
        val ran = LinkedHashMap<File, Ran>()
        val failed = parts.distinctBy { it.file.canonicalFile }.mapNotNull { part ->
            say("trying ${part.name} with initModelOptimized")
            optim(part.file).also { ran[part.file.canonicalFile] = it }.problem?.let { "${part.name}: $it" }
        }
        if (failed.isNotEmpty()) throw Refused("Not merged, initModelOptimized can't run\n" + failed.joinToString("\n") { "  $it" })

        val keys = keys(parts)
        model.parentFile.mkdirs()
        val staging = Files.createTempDirectory(model.parentFile.toPath(), ".merging-").toFile()
        try {
            val made = File(staging, model.name)
            val merged = join(parts.map { it.file.toPath() }, made.toPath(), how, keys)
            say("trying the merged model with initModelOptimized")
            val whole = optim(made)
            whole.problem?.let { throw Refused("Merged but not kept, initModelOptimized can't run the merged model: $it") }
            File(staging, record.name).writeText(json.encodeToString(JsonElement.serializer(), recordFor(parts, keys, made, model, how, merged, whole.runtime) { ran.getValue(it.canonicalFile).runtime }))
            if (record.isFile) carryOver(record, File(staging, record.name))
            if (how.overwrite) data.delete()
            // The record last: with it there, the model is whole
            for (file in listOf(data, model, record)) File(staging, file.name).takeIf { it.isFile }?.let { Files.move(it.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING) }
            return Done(model, record, merged.copy(path = model.toPath()))
        } finally {
            staging.deleteTree()
        }
    }

    /** The record of the merged model at [model]: `merged.json` of `merged.onnx` */
    fun recordOf(model: File): File = File(model.absoluteFile.parentFile, model.nameWithoutExtension + ".json")

    /** A key for each model: the name it was asked for by, a file's without its folder and `.onnx`; a number after a name taken */
    internal fun keys(parts: List<Part>): List<String> {
        val keys = ArrayList<String>()
        for (part in parts) {
            val name = File(part.name).name.removeSuffix(".onnx").ifEmpty { part.file.nameWithoutExtension }
            keys += generateSequence(1) { it + 1 }.map { if (it == 1) name else "$name-$it" }.first { it !in keys }
        }
        return keys
    }

    private fun recordFor(parts: List<Part>, keys: List<String>, made: File, model: File, how: How, merged: MergedOnnx, runtime: String, runtimeOf: (File) -> String): JsonObject {
        val models = keys.zip(parts).associate { (key, part) ->
            val own = linkedMapOf<String, Any?>("file" to part.file.absoluteFile.normalize().path, "sha256" to sha256(part.file), "bytes" to part.file.length(), "initModelOptimized" to runtimeOf(part.file))
            own += merged.models.getValue(key)
            // What it was merged from itself, when its record is still its own
            earlier(part.file, own["sha256"] as String)?.let { own["models"] = it }
            own[DEBUG_PARAMS] = NO_PARAMS
            own[CHECK_RULES] = emptyMap<String, Any>()
            key to own
        }
        return element(
            linkedMapOf(
                "merged" to linkedMapOf(
                    "file" to model.name, "sha256" to sha256(made), "createdAt" to Instant.now().toString(), "how" to if (how.parallel) "parallel" else "chain",
                    "nodes" to merged.nodes, "inputs" to merged.inputs, "outputs" to merged.outputs, "initModelOptimized" to runtime,
                ),
                "models" to models,
            ),
        ).jsonObject
    }

    /** What a person wrote into the record [old] of a merge goes on in [new], the record of the one that takes its place, for each model that is still in it */
    internal fun carryOver(old: File, new: File) {
        val was = runCatching { json.parseToJsonElement(old.readText()).jsonObject["models"]!!.jsonObject }.getOrNull() ?: return
        val record = json.parseToJsonElement(new.readText()).jsonObject
        val models = record.getValue("models").jsonObject.mapValues { (key, model) ->
            val own = (was[key] as? JsonObject).orEmpty().filterKeys { it == DEBUG_PARAMS || it == CHECK_RULES }
            JsonObject(model.jsonObject + own)
        }
        new.writeText(json.encodeToString(JsonElement.serializer(), JsonObject(record + ("models" to JsonObject(models)))))
    }

    internal const val DEBUG_PARAMS = "debugParams"
    internal const val CHECK_RULES = "checkRules"

    /** What [DEBUG_PARAMS] is until someone writes into it: one set, all of it made up */
    internal val NO_PARAMS = JsonObject(mapOf("one" to JsonArray(emptyList())))

    private fun earlier(file: File, sha256: String): JsonElement? = runCatching {
        val record = json.parseToJsonElement(recordOf(file).readText()).jsonObject
        record["models"].takeIf { record["merged"]!!.jsonObject["sha256"]!!.jsonPrimitive.content == sha256 }
    }.getOrNull()

    private fun element(value: Any?): JsonElement = when (value) {
        null -> JsonNull
        is JsonElement -> value
        is Map<*, *> -> JsonObject(value.entries.associate { (k, v) -> k.toString() to element(v) })
        is Iterable<*> -> JsonArray(value.map(::element))
        is Boolean -> JsonPrimitive(value)
        is Number -> JsonPrimitive(value)
        else -> JsonPrimitive(value.toString())
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1 shl 16)
            while (true) { val n = input.read(buffer); if (n < 0) break; digest.update(buffer, 0, n) }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    /** How initModelOptimized runs [file]; the model it opened is closed again */
    private fun initModelOptimized(file: File, say: (String) -> Unit): Ran = try {
        when (val answer = InitModelOptimized.open(file.path, say = say)) {
            is Optimized.OnExecuTorch -> { answer.model.close(); Ran("executorch") }
            // One it keeps there never ran yet: it is opened and checked as initModel does
            is Optimized.OnOnnxRuntime -> if (!answer.kept) Ran(ORT, answer.reasons.joinToString("; ")) else {
                val target = ModelChecks.targetOf(file.path)!!
                ModelChecks.refuseIfFailed(target)
                ModelChecks.checked(target, ImportedModels.open(path = file), say).close()
                Ran(ORT)
            }
            is Optimized.TextOnExecuTorch -> { if (answer.new) answer.session.close(); Ran("executorch", "it is a text model, not one graph") }
        }
    } catch (e: Exception) {
        Ran("", e.message ?: e.javaClass.simpleName)
    }

    private const val ORT = "onnxruntime"
}
