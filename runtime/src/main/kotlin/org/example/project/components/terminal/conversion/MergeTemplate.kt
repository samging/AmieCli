package org.example.project.components.terminal.conversion

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The record of a merge to read and to fill in: what is in the file, with the keys a person writes ([OnnxMerges.DEBUG_PARAMS],
 * [OnnxMerges.CHECK_RULES]) put in empty where a merge of before they were has none. A port or a count is a line of its own, so
 * a model fits the screen. [of] only shows it, [fill] puts the empty keys into the file
 */
object MergeTemplate {
    private const val OLD_RUNTIME = "initModOptim"
    private const val RUNTIME = "initModelOptimized"
    private const val MODELS = "models"

    /** Written over several lines, whatever room there is */
    private val OPEN = setOf("merged", MODELS, "inputs", "outputs")
    private const val WIDTH = 120

    /** The whole record of [merged], or the entry of its [model] as it stands in there, `"right": { … }` */
    fun of(merged: MergedGraphs.Merged, model: String? = null): String {
        val filled = filled(OnnxMerges.recordOf(merged.file))
        if (model == null) return written(filled, "", open = true)
        val models = filled.getValue(MODELS) as JsonObject
        val entry = requireNotNull(models[model]) { "'${merged.name}' has no model '$model', only ${models.keys.joinToString()}" }
        return "${JsonPrimitive(model)}: " + written(entry, "", open = true)
    }

    /** The file [record] with the keys to fill in, when it has them not all; one that can't be read is left for its owner to put right */
    fun fill(record: File) {
        val before = runCatching { Json.parseToJsonElement(record.readText()) }.getOrNull() ?: return
        val filled = runCatching { filled(record) }.getOrNull() ?: return
        if (filled == before) return
        val next = File(record.path + ".new")
        next.writeText(written(filled, "", open = true) + "\n")
        Files.move(next.toPath(), record.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }

    private fun filled(record: File): JsonObject = JsonObject(renamed(Json.parseToJsonElement(record.readText()) as JsonObject).mapValues { (key, value) ->
        when (key) { MODELS -> models(value as JsonObject); "merged" -> renamed(value as JsonObject); else -> value }
    })

    private fun models(all: JsonObject): JsonObject = JsonObject(all.mapValues { (_, value) ->
        val model = renamed(value as JsonObject).mapValues { (key, own) -> if (key == MODELS && own is JsonObject) models(own) else own }
        // Those already there keep their place and what was written in them
        JsonObject(mapOf(OnnxMerges.DEBUG_PARAMS to OnnxMerges.NO_PARAMS, OnnxMerges.CHECK_RULES to JsonObject(emptyMap())).filterKeys { it !in model }.let { model + it })
    })

    /** With the key of today for what it ran on, in the same place */
    private fun renamed(of: JsonObject) = JsonObject(of.entries.associate { (key, value) -> (if (key == OLD_RUNTIME) RUNTIME else key) to value })

    private fun written(value: JsonElement, indent: String, open: Boolean, children: Boolean = false): String {
        if (value !is JsonObject || value.isEmpty()) return line(value)
        if (!open) line(value).takeIf { it.length + indent.length <= WIDTH }?.let { return it }
        val inner = "$indent    "
        return value.entries.joinToString(",\n", "{\n", "\n$indent}") { (key, own) ->
            "$inner${JsonPrimitive(key)}: " + written(own, inner, open = children || key in OPEN, children = key == MODELS)
        }
    }

    private fun line(value: JsonElement): String = when (value) {
        is JsonObject -> if (value.isEmpty()) "{}" else value.entries.joinToString(", ", "{ ", " }") { (key, own) -> "${JsonPrimitive(key)}: ${line(own)}" }
        is JsonArray -> value.joinToString(", ", "[", "]", transform = ::line)
        else -> value.toString()
    }
}
