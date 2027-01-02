package org.example.project.components.terminal.conversion

import org.example.project.util.treeFiles
import org.example.project.util.deleteTree
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.longOrNull
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modules.GROUP_NAME
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The models `vektor onnx merge` made: each is a group of the models in it. A merge is kept among the models, in
 * AMP/models/onnx/<name> ([keep]), where `model list` and initModel find it as any other; one that is only somewhere else is
 * remembered by its path in AMP/merges.json. What it holds is read from the record beside it ([OnnxMerges.recordOf]),
 * so one that was deleted or lost its record is no longer listed.
 */
object MergedGraphs {
    /**
     * What an input or output of a merged model's part became: its [name] in the merged graph, null for one joined to
     * another part, which then is [fromOutput] of the part [fromModel]
     */
    data class Port(val name: String?, val fromModel: String? = null, val fromOutput: String? = null)

    /**
     * A model in a merge: its [key] in the record and the [file] it came from, which may be gone by now, with the [sha256]
     * and [bytes] it had then. [parts] are the models of one that was a merge itself. [debugParams] are the inputs written
     * into the record for [MergeDebug], by the name of their set, and [checkRules] what [MergeRules] holds its outputs to
     */
    data class Part(
        val key: String, val file: File, val sha256: String = "", val bytes: Long = -1,
        val inputs: Map<String, Port> = emptyMap(), val outputs: Map<String, Port> = emptyMap(), val parts: List<Part> = emptyList(),
        val debugParams: Map<String, JsonElement> = emptyMap(), val checkRules: Map<String, JsonElement> = emptyMap(),
    )

    /** [how] is chain or parallel, [runtime] what initModelOptimized ran it on when it was merged, [parts] in the order they were joined */
    data class Merged(
        val name: String, val file: File, val how: String, val parts: List<Part>, val nodes: Int, val runtime: String, val createdAt: String,
        val sha256: String = "", val inputs: List<String> = emptyList(), val outputs: List<String> = emptyList(),
    ) {
        /** The file with its weights beside it, when it has them there, and its record */
        val files: List<File> get() = listOf(file, File(file.path + "_data"), OnnxMerges.recordOf(file)).filter { it.isFile }
    }

    private val json = Json { prettyPrint = true }

    /** The AMP folder; tests give their own */
    internal var amp: () -> File = { ModelFolders.amp.amp }
    private val index: File get() = File(amp(), "merges.json")
    private val folders: ModelFolders get() = ModelFolders(amp())
    private val onnx: File get() = folders.typeDir(ModelFolders.ModelType.ONNX)

    /** Every merge there is now, by name */
    fun all(): List<Merged> {
        val inAmp = File(amp(), "models").walkTopDown().maxDepth(DEPTH).filter { it.isFile && it.extension == "onnx" && OnnxMerges.recordOf(it).isFile }
        val found = (remembered() + inAmp).distinctBy { it.canonicalFile }.mapNotNull(::read)
        // The copy among the models stands for the file it was made from
        val kept = found.filter { inModels(it.file) }.mapNotNull { m -> m.sha256.ifEmpty { null } }.toSet()
        return found.filter { it.sha256 !in kept || inModels(it.file) }.sortedWith(compareBy({ it.name }, { it.file.path }))
    }

    /** Whether [file] is in a model's folder of AMP/models/onnx, where the Models list and initModel find it */
    fun inModels(file: File): Boolean = folderOf(file) != null

    /** The model folder of AMP/models/onnx that [file] is in */
    private fun folderOf(file: File): File? {
        val root = onnx.canonicalFile
        return generateSequence(file.canonicalFile.parentFile) { it.parentFile }.firstOrNull { it.parentFile == root }
    }

    /**
     * The merged [model] put among the models as AMP/models/onnx/<name>, a copy when it is somewhere else, and the merge
     * there. A name another model has gets a number after it; with [replace] a merge of that name makes way. One that is
     * there already is left as it is. Null when [model] has no record of a merge beside it
     */
    @Synchronized
    fun keep(model: File, name: String = model.nameWithoutExtension, replace: Boolean = false): Merged? {
        val merged = read(model) ?: return null
        if (inModels(merged.file)) return merged
        requireName(name)
        all().firstOrNull { inModels(it.file) && it.sha256.isNotEmpty() && it.sha256 == merged.sha256 }?.let { return it }
        val old = named(name).mapNotNull { folderOf(it.file) }.firstOrNull { replace && it.name == name }
        val free = if (old != null) name else generateSequence(1) { it + 1 }.map { if (it == 1) name else "$name-$it" }.first { n ->
            folders.folderList.map { File(it, n) }.filter { it.exists() }.all { convertedFrom(it, merged) }
        }
        onnx.mkdirs()
        val staging = Files.createTempDirectory(onnx.toPath(), ".merging-").toFile()
        try {
            // The names stay: the graph names its weights' file, and the record the graph's
            merged.files.forEach { Files.copy(it.toPath(), File(staging, it.name).toPath()) }
            // What was converted from it stays: the merge that takes its place was tried already, and left its own there
            old?.let { dir -> dir.listFiles { f -> f.extension == "json" }.orEmpty().firstOrNull { it.name == OnnxMerges.recordOf(merged.file).name }?.let { OnnxMerges.carryOver(it, File(staging, it.name)) } }
            old?.let { check(it.deleteTree()) { "'$name' could not be replaced; what is left is in ${it.path}" } }
            val dir = File(onnx, free)
            Files.move(staging.toPath(), dir.toPath())
            folders.logChange("merged   onnx/$free from ${merged.parts.joinToString { it.key }}")
            return read(File(dir, merged.file.name))
        } finally {
            staging.deleteTree()
        }
    }

    /** Whether [dir] holds only what was converted from [merged], as trying it on ExecuTorch leaves: that takes no name from it */
    private fun convertedFrom(dir: File, merged: Merged): Boolean = merged.sha256.isNotEmpty() && dir.parentFile.name != onnx.name &&
        dir.listFiles { f -> f.name.endsWith(".conversion.json") }.orEmpty().let { records -> records.isNotEmpty() && records.all { merged.sha256 in it.readText() } }

    /** [merged] by another name among the models, with what was converted from it; the models in it stay as they are */
    @Synchronized
    fun rename(merged: Merged, name: String): Merged {
        requireName(name)
        val dir = requireNotNull(folderOf(merged.file)) { "'${merged.name}' is not in ${onnx.path}: vektor group import ${merged.file.path} brings it in" }
        require(!folders.modelExists(name)) { "There is a model '$name' already" }
        val inside = merged.file.canonicalFile.relativeTo(dir)
        folders.typesOf(dir.name).forEach { (type, from) -> Files.move(from.toPath(), File(folders.typeDir(type), name).toPath()) }
        folders.logChange("renamed  onnx/${dir.name} to $name")
        return read(File(File(onnx, name), inside.path))!!
    }

    /**
     * Takes [merged] out: the folder of one among the models is deleted, with what was converted from it; one that is
     * somewhere else is only no longer listed, and false comes back. The models it was made from stay
     */
    @Synchronized
    fun remove(merged: Merged): Boolean {
        val dir = folderOf(merged.file)
        if (dir == null) {
            write(remembered().filter { it.canonicalFile != merged.file.canonicalFile })
            return false
        }
        // A folder that has another model beside it keeps that one
        val alone = dir.treeFiles().none { it.extension == "onnx" && it.canonicalFile != merged.file.canonicalFile }
        val gone = if (alone) folders.typesOf(dir.name).map { it.second.deleteTree() }.all { it } else merged.files.map { it.delete() }.all { it }
        check(gone) { "'${merged.name}' could not be removed entirely; what is left is in ${dir.path}" }
        folders.logChange("deleted  onnx/${dir.name}${if (alone) "" else "/" + merged.file.name}, a merge")
        return true
    }

    private fun requireName(name: String) = require(GROUP_NAME.matches(name) && !name.startsWith(".") && name == name.trim()) {
        "'$name' is not a model name: letters, digits, dots, dashes, underscores and spaces, up to 64, no dot first"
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
        write(known + file)
        return true
    }

    private fun write(files: List<File>) {
        val next = File(index.path + ".new")
        next.absoluteFile.parentFile.mkdirs()
        next.writeText(json.encodeToString(files.map { it.path }))
        Files.move(next.toPath(), index.toPath(), StandardCopyOption.REPLACE_EXISTING)
    }

    private fun remembered(): List<File> = runCatching { json.decodeFromString<List<String>>(index.readText()).map(::File) }.getOrDefault(emptyList())

    /** The merge at [model] as its record has it; null when it isn't one */
    fun read(model: File): Merged? = runCatching {
        val record = OnnxMerges.recordOf(model)
        if (!model.isFile || record.length() > MOST_BYTES) return null
        val root = json.parseToJsonElement(record.readText()) as JsonObject
        val merged = root["merged"] as JsonObject
        val parts = parts(root["models"] as JsonObject)
        if (merged.word("file") != model.name || parts.isEmpty()) return null
        val file = model.absoluteFile
        // Among the models it goes by its folder's name, as they do, unless it shares the folder
        val name = folderOf(file)?.takeIf { dir -> dir.treeFiles().count { it.extension == "onnx" } == 1 }?.name ?: model.nameWithoutExtension
        // initModOptim is the key of the records made before 2027, when the call had that name
        Merged(
            name, file, merged.word("how"), parts, (merged["nodes"] as? JsonPrimitive)?.intOrNull ?: 0, merged.word("initModelOptimized").ifEmpty { merged.word("initModOptim") }, merged.word("createdAt"),
            merged.word("sha256"), merged.words("inputs"), merged.words("outputs"),
        )
    }.getOrNull()

    private fun parts(models: JsonObject): List<Part> = models.map { (key, value) ->
        val m = value as JsonObject
        fun ports(of: String) = (m[of] as? JsonObject).orEmpty().mapValues { (_, port) ->
            val p = port as JsonObject
            val from = p["from"] as? JsonObject
            Port((p["name"] as? JsonPrimitive)?.contentOrNull, from?.word("model"), from?.word("output"))
        }
        Part(key, File(m.word("file")), m.word("sha256"), (m["bytes"] as? JsonPrimitive)?.longOrNull ?: -1, ports("inputs"), ports("outputs"), (m["models"] as? JsonObject)?.let(::parts).orEmpty(),
            named(key, m, OnnxMerges.DEBUG_PARAMS), named(key, m, OnnxMerges.CHECK_RULES))
    }

    private fun named(model: String, m: JsonObject, key: String): Map<String, JsonElement> = when (val own = m[key]) {
        null -> emptyMap()
        is JsonObject -> own
        else -> throw Unreadable("\"$key\" of '$model' is no { \"name\": … }")
    }

    private class Unreadable(message: String) : IllegalArgumentException(message)

    /** Why the record of the merge called [name], or at that path, can't be read, after an edit by hand; null when that isn't it */
    fun problem(name: String): String? {
        val record = recordAt(name) ?: return null
        return try {
            (json.parseToJsonElement(record.readText()) as? JsonObject)?.get("models")?.let { parts(it as JsonObject) }
            null
        } catch (e: IllegalArgumentException) {
            "${record.path} can't be read: ${e.message?.lineSequence()?.first()}"
        }
    }

    /** The record beside the model called [name], or at that path, whether or not it can be read; null when there is none */
    fun recordAt(name: String): File? {
        val model = File(name).let { f -> if (f.extension in setOf("onnx", "json")) File(f.absoluteFile.parentFile, f.nameWithoutExtension + ".onnx") else null }
            ?: folders.typeDir(ModelFolders.ModelType.ONNX).let { File(it, name) }.listFiles { f -> f.extension == "onnx" }?.singleOrNull() ?: return null
        val record = OnnxMerges.recordOf(model)
        return record.takeIf { model.isFile && it.isFile }
    }

    /** The merge [name] says: one's name, or the path of its .onnx or its .json record; empty when there is none */
    fun at(name: String): List<Merged> = named(name).ifEmpty {
        val file = File(name)
        if (file.extension !in setOf("onnx", "json")) emptyList() else listOfNotNull(read(File(file.absoluteFile.parentFile, file.nameWithoutExtension + ".onnx"))).ifEmpty { named(file.nameWithoutExtension) }
    }

    /** The one merge [name] says, as [at] finds it; an [IllegalArgumentException] with what there is instead */
    fun only(name: String): Merged {
        val found = at(name)
        require(found.size <= 1) { "Several merged graphs are called '$name': ${found.joinToString { it.file.path }}. group import <file> --name <name> gives one a name of its own" }
        return requireNotNull(found.singleOrNull()) { problem(name) ?: "No merged graph '$name'; group list names them" }
    }

    private fun JsonObject.words(key: String) = (this[key] as? JsonArray).orEmpty().mapNotNull { (it as? JsonPrimitive)?.contentOrNull }

    private fun JsonObject.word(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull.orEmpty()

    private const val DEPTH = 5
    private const val MOST_BYTES = 4L shl 20
}
