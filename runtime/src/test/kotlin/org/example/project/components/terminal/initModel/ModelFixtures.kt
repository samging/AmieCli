package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelSort
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_ENV
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modules.DenseExport
import org.example.project.components.terminal.window.controller.modules.ModelPool
import org.example.project.components.terminal.window.controller.modules.denseStackToOnnx
import org.example.project.components.terminal.window.controller.script.SandboxLogger
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import org.example.project.components.terminal.window.controller.util.SystemStats
import java.io.File
import kotlin.random.Random

/**
 * What the initModel tests open: real ONNX models written the way modelBuilder writes its heads ([denseStackToOnnx]), put
 * where initModel looks (the test AMP, `build/test-amp`), files of the formats that are refused, and a look at what the
 * process holds, to tell that a model leaves nothing behind.
 */
internal object ModelFixtures {
    const val IN = 4
    const val OUT = 3
    val LABELS = listOf("on", "off", "dim")

    /** A text the vector models take: four numbers */
    const val TEXT = "0.1 0.2 0.3 0.4"

    val folders: ModelFolders get() = ModelFolders.amp

    /**
     * A dense head as ONNX: input [batch, [inDim]] float32 -> softmax output [batch, [outDim]]. With [nan] it is a broken
     * one that answers NaN whatever it is given: zero weights, a bias of -1 and Sqrt, so sqrt(-1). (NaN weights won't do:
     * the writer stores them as -3.4e38, which is finite)
     */
    fun denseOnnx(inDim: Int = IN, outDim: Int = OUT, seed: Int = 1, nan: Boolean = false): ByteArray {
        val random = Random(seed)
        val layer = if (nan) DenseExport(FloatArray(inDim * outDim), FloatArray(outDim) { -1f }, inDim.toLong(), outDim.toLong(), "Sqrt")
        else DenseExport(FloatArray(inDim * outDim) { random.nextFloat() - 0.5f }, FloatArray(outDim) { random.nextFloat() * 0.1f }, inDim.toLong(), outDim.toLong(), "Softmax")
        return denseStackToOnnx(listOf(layer), "input", "output", "fixture")
    }

    /**
     * `AMP/models/<type>/<name>` made anew with [files] and a config.json naming [labels]: written where a model comes
     * in, then sorted into the folder of its type, as the app sorts one. Every folder of [name] from an earlier run goes
     * first, what was converted from it too; a folder of no type stays in `imported/`
     */
    fun importedFolder(name: String, files: Map<String, ByteArray>, labels: List<String>? = LABELS, fill: (File) -> Unit = {}): File {
        forget(name)
        val dir = File(folders.imported, name)
        dir.mkdirs()
        files.forEach { (path, bytes) -> File(dir, path).apply { parentFile.mkdirs(); writeBytes(bytes) } }
        labels?.let { l -> File(dir, "config.json").writeText("""{"id2label":{${l.mapIndexed { i, label -> "\"$i\":\"$label\"" }.joinToString(",")}}}""") }
        fill(dir)
        return (ModelSort.sort(folders, dir) as? ModelSort.Sorted.Moved)?.to ?: dir
    }

    /** Every folder of [name] among the types and in `imported/` deleted */
    fun forget(name: String) {
        (folders.typesOf(name).map { it.second } + File(folders.imported, name)).forEach { unseal(it); it.deleteRecursively() }
    }

    /** An ONNX file outside AMP, for initModel by path */
    fun onnxFile(name: String = "loose.onnx"): File =
        File(folders.amp, "loose/$name").apply { parentFile.mkdirs(); writeBytes(denseOnnx()) }

    // A sealed folder from an earlier run can still be deleted (its folders are writable); its files are made writable first
    private fun unseal(dir: File) {
        if (dir.exists()) dir.walkTopDown().forEach { it.setWritable(true, true) }
    }

    /** The script API a run of main.kts gets, headless */
    fun script(): ScriptLogger = SandboxLogger(ScriptEnvironments.open(DEFAULT_ENV), null, CoroutineScope(Dispatchers.IO))

    /** What the process holds now, after the collector ran: what a model must give back when it closes */
    data class Held(val ortSessions: Int, val poolSessions: Int, val threads: Int, val heapBytes: Long, val residentBytes: Long)

    fun held(): Held {
        repeat(3) { System.gc(); Thread.sleep(50) }
        val stats = SystemStats.read()
        return Held(OrtSessions.all.size, ModelPool.liveSessions.size, Thread.activeCount(), stats.heapUsedBytes, stats.residentBytes)
    }

    const val MB = 1024L * 1024L
}
