package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.window.controller.util.ModelMemory
import modelrt.runtime.Model
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import java.io.File
import java.io.IOException
import java.security.MessageDigest

/**
 * ExecuTorch programs with their memory bounded (initModelBounded). To run, a program's weights are packed once more, as the
 * processor reads them fastest: in memory that is all of them again, 5.7 GB for Qwen3 8B. Here they are packed into a file and
 * mapped from it, so the system drops them when another program needs the memory and reads them again; what stays is what the
 * model keeps of a text. The first open writes the file, later ones use it.
 *
 * It is hidden beside a program of AMP/models, so it goes with the model's folder, and in `AMP/models/.packed` for a program
 * elsewhere. Its name holds the program's files as they are: one converted again gets another, and the old one goes.
 */
internal object BoundedPrograms {
    /** ExecuTorch takes paths of up to this many bytes; `.part` is added while the file is written */
    private const val LONGEST = 255 - ".part".length

    /** The program [pte] with its weights [data], bounded; refused, and nothing open, when they can't be kept in a file */
    fun open(pte: File, data: List<File>): Model {
        val packed = packedOf(pte, data)
        try {
            return ModelConversions.runners.loadPteBounded(pte.toPath(), packed.toPath(), data.map { it.toPath() }, Engine.current.threads).also { forgetOld(pte, packed) }
        } catch (e: IOException) {
            throw IllegalStateException("${pte.name}: its weights can't be kept in ${packed.parent} (${e.javaClass.simpleName}: ${e.message}); initModelOptimized keeps them in memory", e)
        }
    }

    /** Where the packed weights of [pte] and [data], as they are now, are or will be */
    fun packedOf(pte: File, data: List<File>): File {
        val name = prefix(pte) + digest((listOf(pte) + data).joinToString("|") { "${it.name}:${it.length()}:${it.lastModified()}" }) + ".packed"
        val beside = File(pte.canonicalFile.parentFile, name)
        return beside.takeIf { isInAmp(pte) && it.path.toByteArray().size <= LONGEST } ?: File(elsewhere(), name)
    }

    /** Deletes what was packed of [pte] when it was another program: all but [packed] */
    fun forgetOld(pte: File, packed: File? = null) {
        val prefix = prefix(pte)
        for (dir in listOf(pte.canonicalFile.parentFile, elsewhere())) {
            dir.listFiles { f -> f.name.startsWith(prefix) && (packed == null || !f.name.startsWith(packed.name)) }?.forEach { it.delete() }
        }
    }

    private fun elsewhere() = File(ModelFolders.amp.root, ".packed").canonicalFile

    private fun isInAmp(pte: File): Boolean = pte.canonicalFile.startsWith(ModelFolders.amp.root.canonicalFile)

    /** Of the program's whole path: two of one name outside AMP are two */
    private fun prefix(pte: File) = ".${pte.nameWithoutExtension.take(40)}-${digest(pte.canonicalPath)}-"

    private fun digest(text: String): String = MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).take(6).joinToString("") { "%02x".format(it) }
}

/** What getStatus() says of how a program runs */
internal fun Model.details(bounded: Boolean): Map<String, Any> = mapOf("bounded" to bounded, "threads" to threads)

/** The program, run on ExecuTorch on the CPU threads chosen here (`--threads N`); [bounded]: as [BoundedPrograms] does */
internal fun ProgramFiles.open(bounded: Boolean): Model =
    if (bounded) BoundedPrograms.open(pte, data) else ModelConversions.runners.loadPte(pte.toPath(), data.map { it.toPath() }, Engine.current.threads)

/** [open], and what it took of the memory noted: a text model's program, which is in no list of its own */
internal fun ProgramFiles.openMeasured(bounded: Boolean): Model = measured(bounded) { open(bounded) }

internal fun ProgramFiles.measured(mapped: Boolean = false, load: () -> Model): Model {
    val (model, grew) = ModelMemory.measuring(load)
    return model.also { ModelMemory.remember(it, grew, pte.length() + data.sumOf(File::length), mapped) }
}
