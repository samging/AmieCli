package org.example.project.components.terminal.conversion

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import org.example.project.amp.ModelFolders
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The models `amie onnx merge` made, wherever they were put: each is a group of the models in it. A merge is remembered by
 * its path in AMP/merges.json, and one under AMP/models is found by its record too. What it holds is read from
 * the record beside it ([OnnxMerges.recordOf]), so one that was deleted or lost its record is no longer listed.
 */
object MergedGraphs {
    /** A model in a merge: its [key] in the record and the [file] it came from, which may be gone by now */
    data class Part(val key: String, val file: File)

    /** [how] is chain or parallel, [runtime] what initModOptim ran it on when it was merged */
    data class Merged(val name: String, val file: File, val how: String, val parts: List<Part>, val nodes: Int, val runtime: String, val createdAt: String)

    private val json = Json { prettyPrint = true }

    /** The AMP folder; tests give their own */
    internal var amp: () -> File = { ModelFolders.amp.amp }
    private val index: File get() = File(amp(), "merges.json")

    /** Every merge there is now, by name */
    fun all(): List<Merged> {
        val inAmp = File(amp(), "models").walkTopDown().maxDepth(DEPTH).filter { it.isFile && it.extension == "onnx" && OnnxMerges.recordOf(it).isFile }
        return (remembered() + inAmp).distinctBy { it.canonicalFile }.mapNotNull(::read).sortedWith(compareBy({ it.name }, { it.file.path }))
    }

    /** Those called [name] */
    fun named(name: String): List<Merged> = all().filter { it.name == name }

    /** Lists the merged [model] from now on; false when it has no record of a merge beside it */
    @Synchronized
    fun remember(model: File): Boolean {
        val file = model.absoluteFile.normalize()
        if (read(file) == null) return false
        val known = remembered()
        if (file in known) return true
        // One on a disk that isn't there now is kept
        val next = File(index.path + ".new")
        next.absoluteFile.parentFile.mkdirs()
        next.writeText(json.encodeToString((known + file).map { it.path }))
        Files.move(next.toPath(), index.toPath(), StandardCopyOption.REPLACE_EXISTING)
        return true
    }

    private fun remembered(): List<File> = runCatching { json.decodeFromString<List<String>>(index.readText()).map(::File) }.getOrDefault(emptyList())

    /** The merge at [model] as its record has it; null when it isn't one */
    fun read(model: File): Merged? = runCatching {
        val record = OnnxMerges.recordOf(model)
        if (!model.isFile || record.length() > MOST_BYTES) return null
        val root = json.parseToJsonElement(record.readText()) as JsonObject
        val merged = root["merged"] as JsonObject
        val parts = (root["models"] as JsonObject).map { (key, m) -> Part(key, File((m as JsonObject).word("file"))) }
        if (merged.word("file") != model.name || parts.isEmpty()) return null
        Merged(model.nameWithoutExtension, model.absoluteFile, merged.word("how"), parts, (merged["nodes"] as? JsonPrimitive)?.intOrNull ?: 0, merged.word("initModOptim"), merged.word("createdAt"))
    }.getOrNull()

    private fun JsonObject.word(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull.orEmpty()

    private const val DEPTH = 5
    private const val MOST_BYTES = 4L shl 20
}
