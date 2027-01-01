package org.example.project.components.terminal.conversion

import modelrt.runtime.ExecuTorchRuntime
import org.example.project.util.deleteTree
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.example.project.amp.ModelFolders
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.time.Instant
import java.util.concurrent.ConcurrentHashMap

/**
 * Where a converted model is kept, `AMP/models/<type>/<name>` (`ptdPte`, `pt2`, `mlpackage`, `aoti`), and the record
 * beside it, `<file>.conversion.json`, of what it was converted from: each file of its source (the ONNX and its external
 * data, or the ExportedProgram) with its size, time and SHA-256, and the options. A model there is never converted again
 * while that holds ([staleness]): only a source whose content really changed, or other options, convert it again, and it
 * is replaced in place. Every conversion, change and check that found a touched but unchanged source is written to
 * `AMP/models/changes.log`. A model put there by hand, with no record, is used as it is.
 */
object ConvertedHome {
    private val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true }

    /** One file of a source as it was converted */
    @Serializable
    data class Stamp(val path: String, val size: Long, val modified: Long, val sha256: String)

    /** The options a model was converted with, as the record keeps them */
    @Serializable
    data class Options(val inputShape: List<Long>? = null, val backend: String, val dtype: String, val sequenceLength: Long, val dims: Map<String, Long> = emptyMap()) {
        override fun toString(): String = buildList {
            inputShape?.let { add("inputShape $it") }
            add(backend); add(dtype); add("sequence $sequenceLength")
            if (dims.isNotEmpty()) add("dims $dims")
        }.joinToString(", ")

        companion object {
            fun of(o: OptimOptions) = Options(o.inputShape?.toList(), o.backend.cliName, o.dtype.cliName, o.sequenceLength, o.dims)
        }
    }

    /** `<file>.conversion.json` */
    @Serializable
    data class Record(
        val target: String,
        val files: List<String>,
        val source: String,
        val sourceFiles: List<Stamp>,
        val options: Options,
        val route: String,
        val convertedAt: String,
        val seconds: Double,
        /** What its user should know each time it opens: it runs, less like its source (it failed the strict check) */
        val warning: String? = null,
    )

    /** Whether a kept model still is its source's */
    sealed interface Staleness {
        /** Its source's files are as they were, by size and time */
        data object Current : Staleness

        /** A file's time (or size) changed, but its content is the same: [record] is the record with the times as they are now */
        data class Touched(val record: Record, val files: List<String>) : Staleness

        /** It must be converted again: [reasons] */
        data class Changed(val reasons: List<String>) : Staleness
    }

    /** Where [name] converted to [type] is kept */
    fun homeOf(folders: ModelFolders, type: ModelFolders.ModelType, name: String): File =
        folders.typeDir(type, name) ?: throw IllegalArgumentException("'$name' is no name a folder can have")

    fun recordFile(model: File): File = File(model.absoluteFile.parentFile, model.name + ".conversion.json")

    fun read(model: File): Record? = recordFile(model).takeIf { it.isFile }?.let { f -> runCatching { json.decodeFromString(Record.serializer(), f.readText()) }.getOrNull() }

    fun write(model: File, record: Record) {
        recordFile(model).writeText(json.encodeToString(Record.serializer(), record))
        // What initModelBounded packed of the program that was here before
        if (model.extension.equals("pte", true)) BoundedPrograms.forgetOld(model, BoundedPrograms.packedOf(model, ExecuTorchRuntime.weightsOf(model.toPath()).map { it.toFile() }))
    }

    /**
     * Whether [record] still holds for [sourceFiles] (the source's files now, relative to [base]) and [options]. Thorough:
     * a file whose size or time differs is read whole and its SHA-256 compared before it counts as changed, so a copy, a
     * move or a touch converts nothing; a file gone, a file added (new external data) or other options do
     */
    fun staleness(record: Record, base: File, sourceFiles: List<String>, options: Options): Staleness {
        val reasons = ArrayList<String>()
        if (record.options != options) reasons += "asked with other options: ${record.options} before, $options now"
        val recorded = record.sourceFiles.associateBy { it.path }
        (sourceFiles - recorded.keys).forEach { reasons += "$it is new among its files" }
        val touched = ArrayList<String>()
        val now = record.sourceFiles.map { stamp ->
            val file = File(base, stamp.path)
            when {
                stamp.path !in sourceFiles || !file.isFile -> { reasons += "${stamp.path} is gone"; stamp }
                file.length() == stamp.size && file.lastModified() == stamp.modified -> stamp
                else -> {
                    val sha = sha256(file)
                    if (sha == stamp.sha256 && file.length() == stamp.size) {
                        touched += stamp.path
                        stamp.copy(modified = file.lastModified())
                    } else {
                        reasons += "${stamp.path} changed: ${stamp.size} bytes, sha256 ${stamp.sha256.take(12)} before; ${file.length()} bytes, sha256 ${sha.take(12)} now"
                        stamp
                    }
                }
            }
        }
        return when {
            reasons.isNotEmpty() -> Staleness.Changed(reasons)
            touched.isNotEmpty() -> Staleness.Touched(record.copy(sourceFiles = now), touched)
            else -> Staleness.Current
        }
    }

    /** [files] (relative to [base]) as they are now, each read whole for its SHA-256 */
    fun stamps(base: File, files: List<String>): List<Stamp> = files.map { path ->
        val file = File(base, path)
        Stamp(path, file.length(), file.lastModified(), sha256(file))
    }

    fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered(1 shl 20).use { input ->
            val buffer = ByteArray(1 shl 20)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    // One conversion into one place at a time in this process
    private val locks = ConcurrentHashMap<String, Any>()

    fun <T> locked(place: File, block: () -> T): T = synchronized(locks.computeIfAbsent(place.absolutePath) { Any() }) { block() }

    /**
     * [names] (files or folders, such as an `.mlpackage`) of [staging] moved into [dir] in place of what is there; the
     * staging folder is removed. Each is renamed, on the same volume, so nothing is copied
     */
    fun moveInto(staging: File, dir: File, names: List<String>): List<File> {
        dir.mkdirs()
        val moved = names.map { name ->
            val from = File(staging, name)
            val to = File(dir, name)
            if (to.isDirectory) to.deleteTree()
            Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
            to
        }
        staging.deleteTree()
        return moved
    }

    fun now(): String = Instant.now().toString()
}
