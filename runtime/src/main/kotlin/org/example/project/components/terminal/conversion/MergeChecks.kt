package org.example.project.components.terminal.conversion

import org.example.project.util.treeFiles
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.window.controller.huggingFace.HfVerify
import org.example.project.components.terminal.window.controller.huggingFace.ModelOrigins
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.onnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import java.io.File
import kotlin.math.abs
import kotlin.random.Random

/**
 * A merge held against its record: whether the merged file and the models it was made of are still the ones the record
 * names, where each model comes from, and whether the merged graph answers as the models do.
 */
object MergeChecks {
    /**
     * A model of the merge: the [file] that has the bytes the record names, or null and the [problem]. [moved] when that
     * is not where the record has it; [origin] is null when it wasn't asked for
     */
    data class Source(val key: String, val file: File?, val problem: String?, val moved: Boolean = false, val origin: ModelOrigins.Origin? = null)

    /** An output of the merged graph beside the model's own: the largest [difference] of a value, and the largest value */
    data class Output(val model: String, val name: String, val difference: Double, val largest: Double) {
        val same: Boolean get() = difference <= TOLERANCE * maxOf(largest, SMALLEST)
    }

    /** Both ran on the same input: their [outputs]; [problem] when they couldn't be compared */
    data class Compared(val outputs: List<Output>, val problem: String? = null)

    /** Why the merged file isn't the one its record names; null when it is */
    fun changed(merged: MergedGraphs.Merged): String? = when {
        merged.sha256.isEmpty() -> "its record has no SHA-256 to check it by"
        HfVerify.digest(merged.file).sha256 != merged.sha256 -> "it has changed since it was merged: its SHA-256 is not the record's"
        else -> null
    }

    /**
     * The models of [parts], those of a merge in the merge too. One that is gone or changed where the record has it is
     * looked for in AMP/models by its bytes
     */
    fun sources(parts: List<MergedGraphs.Part>, folders: ModelFolders = ModelFolders.amp, origin: ((File) -> ModelOrigins.Origin)? = null, within: String = ""): List<Source> = parts.flatMap { part ->
        val key = within + part.key
        val here = part.file.takeIf { it.isFile }
        val file = here?.takeIf { matches(it, part) } ?: folders.root.treeFiles { !it.name.startsWith(".") }
            .filter { it.isFile && it.extension == "onnx" && it != here }.firstOrNull { matches(it, part) }
        val problem = when {
            part.sha256.isEmpty() -> "the record has no SHA-256 of it"
            file != null -> null
            here != null -> "${part.file.path} has changed since it was merged, and no model of AMP is the one that was"
            else -> "${part.file.path} is gone, and no model of AMP is the one that was merged"
        }
        // Where a merge comes from is where its models do
        val own = Source(key, file, problem, file != null && file != here, if (file != null && part.parts.isEmpty()) origin?.invoke(file) else null)
        listOf(own) + sources(part.parts, folders, origin, "$key/")
    }

    private fun matches(file: File, part: MergedGraphs.Part) =
        part.sha256.isNotEmpty() && (part.bytes < 0 || file.length() == part.bytes) && HfVerify.digest(file).sha256 == part.sha256

    /**
     * The models of [merged] run one after another as the merge joined them, then the merged graph, on the same input:
     * noise for what is a picture or a sound, tokens for a text. [fileOf] has each model's file by its key. One is open at a time
     */
    fun compare(merged: MergedGraphs.Merged, fileOf: Map<String, File>): Compared {
        val feeds = LinkedHashMap<String, Any>()
        val gave = HashMap<String, Map<String, Tensor>>()
        try {
            for (part in merged.parts) {
                val file = fileOf[part.key] ?: return Compared(emptyList(), "'${part.key}' isn't there to compare with")
                if (part.outputs.isEmpty()) return Compared(emptyList(), "the record doesn't say what '${part.key}' became")
                gave[part.key] = opened(file) { model -> run(model, part, feeds, gave) }
            }
        } catch (e: Exception) {
            return Compared(emptyList(), e.message ?: e.javaClass.simpleName)
        }
        val whole = try {
            opened(merged.file) { it.run(feeds) }
        } catch (e: Exception) {
            return Compared(emptyList(), "the merged graph failed on what its models took: ${e.message ?: e.javaClass.simpleName}")
        }
        val outputs = merged.parts.flatMap { part ->
            part.outputs.mapNotNull { (name, port) ->
                val theirs = gave.getValue(part.key)[name]
                val ours = whole[port.name ?: return@mapNotNull null]
                if (theirs == null || ours == null) return Compared(emptyList(), "output $name of '${part.key}' is missing")
                difference(part.key, name, theirs, ours)
            }
        }
        return if (outputs.isEmpty()) Compared(outputs, "the merged graph has no output of its models") else Compared(outputs)
    }

    /** [part]'s outputs: fed by the parts before it where it was joined to them, by [feeds] elsewhere, which gets what it lacks */
    private fun run(model: onnxModel, part: MergedGraphs.Part, feeds: MutableMap<String, Any>, gave: Map<String, Map<String, Tensor>>): Map<String, Tensor> {
        val joined = part.inputs.filterValues { it.fromModel != null }.mapValues { (name, port) ->
            gave[port.fromModel]?.get(port.fromOutput) ?: error("input $name of '${part.key}' is fed by ${port.fromOutput} of '${port.fromModel}', which gave none")
        }
        val open = model.inputs.filter { it.name !in joined }
        val names = open.associate { it.name to (part.inputs[it.name]?.name ?: error("the record doesn't say what input ${it.name} of '${part.key}' became")) }
        // An input shared with a model before it has its value already
        val shared = names.filterValues { it in feeds }.mapValues { (_, name) -> feeds.getValue(name) }
        val hints = ModelChecks.imageHints(model)
        var last: Exception? = null
        for (side in listOf(null) + ModelChecks.OTHER_SIDES.toList()) {
            val own = if (open.isEmpty()) emptyMap() else (if (side == null) ModelChecks.zeroFeeds(open, hints) else ModelChecks.zeroFeeds(open, hints, side))
                ?: error("'${part.key}' takes an input no value can be made up for: ${open.joinToString()}")
            val mine = own.mapValues { (name, tensor) -> shared[name] ?: noise(name, tensor as Tensor) }
            try {
                return model.run(joined + mine).also { mine.forEach { (name, value) -> feeds[names.getValue(name)] = value } }
            } catch (e: Exception) {
                last = last ?: e
            }
        }
        throw IllegalStateException("'${part.key}' failed on the input it declares: ${last?.message}", last)
    }

    /** Values that tell two graphs apart, which zeros may not; what a model takes only certain values of (a mask, a scale, positions) stays */
    private fun noise(name: String, tensor: Tensor): Tensor {
        val lower = name.lowercase()
        val random = Random(name.hashCode())
        val shape = tensor.shape.toLongArray()
        return when (val data = tensor.data) {
            is FloatArray -> if (listOf("mask", "speed", "scale").any { it in lower }) tensor else Tensor.of(FloatArray(data.size) { random.nextFloat() }, *shape)
            is LongArray -> if ("input_ids" in lower) Tensor.of(LongArray(data.size) { random.nextLong(1, MOST_TOKEN) }, *shape) else tensor
            is IntArray -> if ("input_ids" in lower) Tensor.of(IntArray(data.size) { random.nextInt(1, MOST_TOKEN.toInt()) }, *shape) else tensor
            else -> tensor
        }
    }

    internal fun difference(model: String, name: String, theirs: Tensor, ours: Tensor): Output {
        if (theirs.shape != ours.shape) return Output(model, name, Double.POSITIVE_INFINITY, 0.0)
        // Whole numbers are compared as they are: a float would round them
        if (theirs.data is LongArray && ours.data is LongArray) return Output(model, name, if (theirs.data.contentEquals(ours.data)) 0.0 else Double.POSITIVE_INFINITY, 0.0)
        val a = theirs.floats()
        val b = ours.floats()
        var most = 0.0
        var largest = 0.0
        for (i in a.indices) {
            if (a[i] == b[i]) { if (a[i].isFinite()) largest = maxOf(largest, abs(a[i].toDouble())); continue }
            // NaN tells nothing: a graph that gives it isn't shown to answer as the model does
            if (!a[i].isFinite() || !b[i].isFinite()) return Output(model, name, Double.POSITIVE_INFINITY, largest)
            most = maxOf(most, abs(a[i].toDouble() - b[i].toDouble()))
            largest = maxOf(largest, abs(a[i].toDouble()))
        }
        return Output(model, name, most, largest)
    }

    private fun <T> opened(file: File, use: (onnxModel) -> T): T {
        val model = openOnnxModel(file.toPath())
        return try { use(model) } finally { model.close() }
    }

    /** Joined graphs are optimized otherwise than apart, which moves the last digits: this much of the largest value */
    private const val TOLERANCE = 1e-3
    private const val SMALLEST = 1e-3
    private const val MOST_TOKEN = 100L
}
