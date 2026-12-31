package org.example.project.components.terminal.window.controller.huggingFace

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.io.File
import java.io.IOException

/**
 * The models a program needs, described in a JSON file, which `importFromHuggingFace(File)` brings in:
 *
 * ```json
 * {"models": [
 *     {"repo": "Xenova/distilbert-base-uncased-finetuned-sst-2-english", "name": "sst2"},
 *     {"repo": "https://huggingface.co/owner/repo/blob/main/onnx/model_quantized.onnx", "name": "small"},
 *     "owner/other"
 * ]}
 * ```
 * The list alone, without `models` around it, is read too. `repo` is what importFromHuggingFace takes, an address when one file or
 * revision is meant; `name` is the folder's name, the repo's own without it. Anything else in there is refused, so that a
 * key written wrong is not passed over.
 */
object HfModelList {
    data class Entry(val repo: String, val name: String) {
        /** The name it is opened by */
        val local: String get() = if (name.isBlank()) HfRef.parse(repo).defaultName else HfRef.localName(name)
    }

    /** The models [file] describes, each once; an [HfException] of [HfProblem.BAD_INPUT] says what is wrong with it, before anything is downloaded */
    fun read(file: File): List<Entry> {
        val json = try {
            Json.parseToJsonElement(file.readText())
        } catch (e: IOException) {
            throw bad(file, "it can't be read (${e.message})")
        } catch (e: SerializationException) {
            throw bad(file, "it is not JSON (${e.message?.lineSequence()?.first()})")
        }
        val list = (if (json is JsonObject) json.also { known(file, it, "the file", setOf("models")) }["models"] else json) as? JsonArray
            ?: throw bad(file, "it holds no list of models: write {\"models\": [{\"repo\": \"owner/name\", \"name\": \"mine\"}]}")
        val entries = list.mapIndexed { i, e -> entry(file, i + 1, e) }.distinct()
        entries.groupBy { it.local.lowercase() }.values.firstOrNull { it.size > 1 }?.let { same ->
            throw bad(file, "${same.joinToString(" and ") { it.repo }} would both be ${same.first().local}: give one another \"name\"")
        }
        return entries
    }

    private fun entry(file: File, number: Int, e: JsonElement): Entry {
        fun text(value: JsonElement?, what: String): String = (value as? JsonPrimitive)?.takeIf { it.isString }?.content
            ?: throw bad(file, "model $number: $what is no text")
        val entry = if (e is JsonObject) {
            known(file, e, "model $number", setOf("repo", "name"))
            Entry(text(e["repo"] ?: throw bad(file, "model $number has no \"repo\""), "repo"), e["name"]?.let { text(it, "name") }.orEmpty())
        } else Entry(text(e, "it"), "")
        try {
            HfRef.parse(entry.repo)
        } catch (e: HfException) {
            throw bad(file, "model $number: ${e.message}")
        }
        return entry
    }

    private fun known(file: File, o: JsonObject, where: String, keys: Set<String>) {
        (o.keys - keys).firstOrNull()?.let { throw bad(file, "$where has \"$it\", which means nothing here: ${keys.joinToString(" and ") { k -> "\"$k\"" }} do") }
    }

    private fun bad(file: File, why: String) = HfException(HfProblem.BAD_INPUT, "${file.path}: $why")
}
