package org.example.project.components.terminal.window.controller.modelLoaders

import ai.onnxruntime.OrtSession
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.TaskProgress
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.util.bytes
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

/**
 * ONNX models with their memory bounded, as BoundedPrograms does it for ExecuTorch. ONNX Runtime packs a model's weights as the
 * processor reads them fastest and keeps them in memory, beside the ones it read: 615 MB for the bge encoder. It can write the packed
 * ones into a file and map them from there, so the system drops them when another program needs the memory and reads them again:
 * 55 MB stay. The kernels are the same, so it answers the same and as fast. The first open writes the file, later ones use it.
 *
 * It is in `AMP/models/.packed`. Its name holds the model file as it is, ONNX Runtime's version and the processor, which the packing is
 * for: where one of them changes another is written and the old one goes.
 */
internal object BoundedOnnx {
    /** A packed weight is at most about twice as big as the one it is made of; what the disk has to have */
    private const val ROOM = 2.2

    /** What is left of a program that was stopped while it packed is deleted after this long */
    private const val ABANDONED_MS = 60 * 60 * 1000L

    /** The model [onnx] with its weights packed in a file beside it, written when it isn't there; refused when it can't be */
    @Synchronized
    fun packedOf(onnx: File, name: String): File {
        val packed = fileOf(onnx)
        if (!packed.isFile || !dataOf(packed).isFile) write(onnx, packed, name)
        forgetOld(onnx, packed)
        return packed
    }

    /** How a packed model is opened: it is optimized already, and doing it again would take its weights into memory */
    fun asItIs(options: OrtSession.SessionOptions) = options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)

    fun fileOf(onnx: File): File {
        val now = listOf(onnx.length(), onnx.lastModified(), OrtSessions.env.version, processor).joinToString("|")
        return File(home(), prefix(onnx) + digest(now) + ".onnx")
    }

    private fun dataOf(packed: File) = File(packed.path + ".data")

    private fun home() = File(ModelFolders.amp.root, ".packed").canonicalFile

    private fun write(onnx: File, packed: File, name: String) {
        val home = packed.parentFile.apply { mkdirs() }
        val needed = (OrtSessions.weightBytes(onnx.path) * ROOM).toLong()
        fun refused(why: String, cause: Exception? = null): Nothing = throw IllegalStateException(
            "$name can't be bounded: its weights can't be kept in $home ($why); initModel keeps them in memory", cause)
        if (home.usableSpace < needed) refused("${bytes(needed)} are needed there and ${bytes(home.usableSpace)} are free")
        // The graph names its data file, so both are written under their own names, in a folder of this write, and moved
        val part = try {
            Files.createTempDirectory(home.toPath(), packed.nameWithoutExtension + "-").toFile()
        } catch (e: IOException) {
            refused("${e.javaClass.simpleName}: ${e.message}", e)
        }
        try {
            val graph = File(part, packed.name)
            TaskProgress.track("packing $name", listOf("ONNX Runtime writes its weights to a file, once")) { step ->
                step(0)
                OrtSessions.sessionOptions().use { options ->
                    // The level above fits the graph to this processor too, which gains a text model nothing
                    options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT)
                    options.setOptimizedModelFilePath(graph.path)
                    options.addConfigEntry("session.optimized_model_external_initializers_file_name", dataOf(packed).name)
                    options.addConfigEntry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
                    options.addConfigEntry("session.save_external_prepacked_constant_initializers", "1")
                    OrtSessions.env.createSession(onnx.path, options).close()
                }
            }
            // A model of small weights alone has none outside its graph: an empty file says it was written
            dataOf(graph).createNewFile()
            // The graph last: where it is, its data is
            move(dataOf(graph), dataOf(packed))
            move(graph, packed)
            logInternal("bounded: $name packed into ${packed.path} (${bytes(packed.length() + dataOf(packed).length())})")
        } catch (e: IOException) {
            refused("${e.javaClass.simpleName}: ${e.message}", e)
        } finally {
            part.deleteRecursively()
        }
    }

    // Another program may have written the same meanwhile, and have it mapped, which Windows doesn't let anyone replace: it is used
    private fun move(from: File, to: File) {
        try {
            Files.move(from.toPath(), to.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (e: IOException) {
            if (to.length() != from.length()) throw e
        }
    }

    /** Deletes what was packed of [onnx] when it, ONNX Runtime or the processor was another: all but [packed] */
    private fun forgetOld(onnx: File, packed: File) {
        val kept = setOf(packed.name, dataOf(packed).name)
        home().listFiles { f -> f.name.startsWith(prefix(onnx)) && f.name !in kept }?.forEach { old ->
            if (!old.isDirectory) old.delete()
            else if (System.currentTimeMillis() - old.lastModified() > ABANDONED_MS) old.deleteRecursively()
        }
    }

    /** Of the whole path: two of one name are two */
    private fun prefix(onnx: File): String = onnx.canonicalFile.let { ".${(it.parentFile?.name ?: it.nameWithoutExtension).take(40)}-${digest(it.path)}-" }

    private fun digest(text: String): String = MessageDigest.getInstance("SHA-256").digest(text.toByteArray()).take(6).joinToString("") { "%02x".format(it) }

    /** The processor by name: an AMP folder carried to another computer is packed again there */
    private val processor: String by lazy {
        val name = runCatching {
            when {
                File("/proc/cpuinfo").isFile -> File("/proc/cpuinfo").useLines { lines ->
                    lines.takeWhile { it.isNotBlank() }.filter { l -> listOf("model name", "flags", "Features", "CPU part").any(l::startsWith) }.joinToString()
                }
                File("/usr/sbin/sysctl").canExecute() -> ProcessBuilder("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").start().inputStream.bufferedReader().use { it.readText().trim() }
                else -> System.getenv("PROCESSOR_IDENTIFIER").orEmpty()
            }
        }.getOrDefault("")
        "${System.getProperty("os.name")} ${System.getProperty("os.arch")} $name"
    }
}
