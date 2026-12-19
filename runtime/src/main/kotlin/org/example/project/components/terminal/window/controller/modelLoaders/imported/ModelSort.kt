package org.example.project.components.terminal.window.controller.modelLoaders.imported

import org.example.project.amp.ModelFolders
import org.example.project.amp.ModelFolders.ModelType
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Which `AMP/models/<type>` a model folder belongs in ([ModelType]), and the move there. A folder is of the type of the
 * model it opens as: its ONNX first, then the format its `source.json` names, then the first by [ModelFormat.order];
 * what runs here plays no part, so a folder sorts the same on every machine. A folder with none of those is of its
 * ExecuTorch program (`.pte`), else its ExportedProgram (`.pt2`), else of the weights it has.
 */
object ModelSort {
    /** The type of the model in [folder]; null when it has none the app knows */
    fun typeOf(folder: File): ModelType? {
        if (!folder.isDirectory) return null
        val scan = ModelFormats.scan(folder)
        val chosen = ImportedModels.resolve(scan, folder.name, missing = { null }) as? Resolution.Chosen
        chosen?.let { ModelType.ofWord(it.candidate.format.word) }?.let { return it }
        val refused = scan.refused.map { it.file.extension.lowercase() }
        return when {
            "pte" in refused -> ModelType.PTD_PTE
            "pt2" in refused -> ModelType.PT2
            else -> scan.weightsOnly.firstNotNullOfOrNull { ModelType.ofWord(it.extension) }
        }
    }

    /** What happened to one folder when it was sorted */
    sealed interface Sorted {
        data class Moved(val from: File, val to: File, val type: ModelType) : Sorted
        data class Unknown(val folder: File) : Sorted
        data class Taken(val folder: File, val there: File) : Sorted
        data class Failed(val folder: File, val to: File, val reason: String) : Sorted
    }

    /**
     * [folder] renamed into `AMP/models/<its type>/<its name>`: atomically, on one volume, nothing copied. A folder of
     * no known type, or whose place is taken, stays where it is. Every move is written to `AMP/models/changes.log`
     */
    fun sort(folders: ModelFolders, folder: File): Sorted {
        val type = typeOf(folder) ?: return Sorted.Unknown(folder)
        val to = File(folders.typeDir(type), folder.name)
        if (to.exists()) return Sorted.Taken(folder, to)
        return try {
            Files.createDirectories(to.parentFile.toPath())
            Files.move(folder.toPath(), to.toPath(), StandardCopyOption.ATOMIC_MOVE)
            folders.logChange("sorted   ${folder.parentFile.name}/${folder.name} -> ${type.folder}/${folder.name}: it is ${type.label}")
            Sorted.Moved(folder, to, type)
        } catch (e: Exception) {
            Sorted.Failed(folder, to, e.message ?: e::class.simpleName.orEmpty())
        }
    }
}
