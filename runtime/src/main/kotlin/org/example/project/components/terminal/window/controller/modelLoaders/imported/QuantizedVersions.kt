package org.example.project.components.terminal.window.controller.modelLoaders.imported

import org.example.project.util.treeFiles
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.huggingFace.ImportedList
import java.io.File

/**
 * The data-type versions of one ONNX model: the full-precision `model.onnx` and the versions with a variant suffix,
 * `model_quantized.onnx`, `model_int8.onnx`, `model_fp16.onnx`… Once a model was quantized, its quantized version is
 * the model: it is what opens, and the old versions are discarded, so a folder never keeps two copies of one model
 * that disagree. The 8-bit versions come first (the CPU runs them best), then the 4-bit ones.
 *
 * Only a model folder the app manages is changed (`AMP/models/<type>/<name>`); a model opened by its path outside AMP
 * is the person's, and is only read.
 */
object QuantizedVersions {
    /** The quantized variants, the preferred first */
    val QUANTIZED: List<String> = listOf("quantized", "quant", "int8", "uint8", "q8", "q4", "int4", "q4f16", "bnb4")

    /** The other data-type versions, which a quantized one replaces too, but which don't replace the full model */
    val OTHER_DTYPES: List<String> = listOf("fp16", "o1", "o2", "o3", "o4")

    private val versioned = Regex("^(.+?)_(${(QUANTIZED + OTHER_DTYPES).joinToString("|")})$", RegexOption.IGNORE_CASE)

    /** The base model and the variant [file]'s name says: `model_int8.onnx` is `model` and `int8`, `model.onnx` is `model` and null */
    fun versionOf(file: File): Pair<String, String?> {
        val stem = file.name.removeSuffix(".onnx").removeSuffix(".ONNX")
        val match = versioned.find(stem) ?: return stem to null
        return match.groupValues[1] to match.groupValues[2].lowercase()
    }

    /** Whether [variant] is a quantized one */
    fun isQuantized(variant: String?): Boolean = variant != null && variant.lowercase() in QUANTIZED

    /** Where a version ranks, the lowest taken: a quantized one in [QUANTIZED]'s order, then the full model, then the rest */
    fun rank(variant: String?): Int = when {
        variant == null -> QUANTIZED.size
        isQuantized(variant) -> QUANTIZED.indexOf(variant.lowercase())
        else -> QUANTIZED.size + 1 + OTHER_DTYPES.indexOf(variant.lowercase()).let { if (it < 0) OTHER_DTYPES.size else it }
    }

    /**
     * In the managed model folder [dir], every ONNX model that has a quantized version keeps only its preferred quantized
     * one: the full-precision file and every other version of it are deleted, with their external data, and taken out of
     * `source.json`, so `hf verify` checks what is there. What was deleted; nothing when no model has a quantized version
     */
    fun supersede(dir: File, say: (String) -> Unit = ::logInternal): List<File> {
        if (!dir.isDirectory) return emptyList()
        val onnx = dir.treeFiles().filter { it.name.endsWith(".onnx", ignoreCase = true) }.toList()
        val discarded = ArrayList<File>()
        onnx.groupBy { it.parentFile to versionOf(it).first }.forEach { (_, versions) ->
            val keep = versions.filter { isQuantized(versionOf(it).second) }.minByOrNull { rank(versionOf(it).second) } ?: return@forEach
            val old = versions.filter { it != keep }
            if (old.isEmpty()) return@forEach
            old.forEach { file ->
                val parts = listOf(file) + file.parentFile.listFiles { f -> f.name == "${file.name}.data" || f.name.startsWith("${file.name}_data") }.orEmpty()
                parts.forEach { part -> if (part.delete()) discarded += part }
            }
            say("initModel: ${keep.relativeToOrSelf(dir).invariantSeparatorsPath} is the quantized version (${versionOf(keep).second}), so it is the model now; " +
                "${old.joinToString { it.relativeToOrSelf(dir).invariantSeparatorsPath }} discarded")
        }
        if (discarded.isNotEmpty()) forget(dir, discarded)
        return discarded
    }

    // source.json lists every file the import brought; the discarded ones go from it. An import sealed it read-only
    // (ModelSeal), so it is made writable for the write and sealed again after
    private fun forget(dir: File, discarded: List<File>) {
        val source = ImportedList.read(dir) ?: return
        val gone = discarded.map { it.relativeToOrSelf(dir).invariantSeparatorsPath }.toSet()
        val file = File(dir, ImportedList.SOURCE)
        val sealed = !file.canWrite()
        runCatching {
            if (sealed) file.setWritable(true, true)
            ImportedList.write(dir, source.copy(files = source.files.filter { it.path !in gone }))
        }.onFailure { logInternal("initModel: source.json of ${dir.name} could not be updated: ${it.message}") }
        if (sealed) file.setWritable(false, false)
    }
}
