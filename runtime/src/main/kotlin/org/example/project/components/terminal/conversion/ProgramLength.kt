package org.example.project.components.terminal.conversion

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import java.io.File
import java.lang.management.ManagementFactory

/**
 * How many tokens a text model's program keeps, the question and the answer together. It is fixed when the program is made:
 * its keys and values are kept inside it, whole from the start, so more tokens are more memory each time it is open
 * (Qwen3 8B: 295 KB a token, 1.2 GB for 4096), whatever it is asked.
 */
internal object ProgramLength {
    /** Without a word from the caller: a few pages and an answer */
    const val DEFAULT = 4096

    /** What every machine is given, whatever its memory */
    const val LEAST = 1024

    /** The part of the machine's memory that the kept keys and values of a program nobody gave a length may take */
    private const val SHARE = 8

    /** The tokens for a model of [config] (its config.json): [asked], refused past what the model was made for, else as many as [memory] has room for */
    fun of(name: String, asked: Int?, config: JsonObject, memory: Long = physicalBytes()): Int {
        val most = most(config)
        if (asked != null) {
            require(most == null || asked <= most) { "$name was made for texts of up to $most tokens; sequenceLength = $asked is more" }
            return asked
        }
        var tokens = DEFAULT
        val each = bytesPerToken(config)
        while (tokens > LEAST && each != null && memory > 0 && tokens * each > memory / SHARE) tokens /= 2
        return minOf(tokens.toLong(), most ?: Long.MAX_VALUE).toInt()
    }

    /** The longest text the model was made for; one that turns its positions otherwise past a length (longrope) stays under it */
    private fun most(config: JsonObject): Long? {
        val rope = listOf("rope_parameters", "rope_scaling").firstNotNullOfOrNull { config[it] as? JsonObject }
        val long = rope?.get("rope_type")?.jsonPrimitive?.content == "longrope"
        return (if (long) number(config, "original_max_position_embeddings") else null)
            ?: number(config, "max_position_embeddings") ?: number(config, "n_positions")
    }

    /** What a token's keys and values take, in float32, over every layer; null when the config doesn't say */
    fun bytesPerToken(config: JsonObject): Long? {
        val layers = number(config, "num_hidden_layers") ?: return null
        val heads = number(config, "num_attention_heads") ?: return null
        val size = number(config, "head_dim") ?: ((number(config, "hidden_size") ?: return null) / heads)
        return layers * (number(config, "num_key_value_heads") ?: heads) * size * 2 * Float.SIZE_BYTES
    }

    fun configIn(dir: File): JsonObject =
        runCatching { Json.parseToJsonElement(File(dir, "config.json").readText()).jsonObject }.getOrDefault(JsonObject(emptyMap()))

    /** Why the program of [files] is slow here, when it and what it keeps don't fit the machine's memory; null when they do */
    fun tooBig(files: ProgramFiles, config: JsonObject, memory: Long = physicalBytes()): String? {
        val takes = (listOf(files.pte) + files.data).sumOf { it.length() } + (bytesPerToken(config) ?: 0) * files.tokens
        return if (memory <= 0 || takes <= memory) null else
            "it takes about ${gigabytes(takes)} of memory and this machine has ${gigabytes(memory)}: it reads its weights from the disk as it goes, which is many times slower"
    }

    private fun gigabytes(bytes: Long) = "%.1f GB".format(java.util.Locale.US, bytes / 1e9)

    private fun number(config: JsonObject, name: String): Long? = runCatching { config[name]?.jsonPrimitive?.longOrNull }.getOrNull()?.takeIf { it > 0 }

    /** The machine's memory, 0 when it can't be told */
    private fun physicalBytes(): Long =
        (ManagementFactory.getOperatingSystemMXBean() as? com.sun.management.OperatingSystemMXBean)?.totalMemorySize ?: 0
}
