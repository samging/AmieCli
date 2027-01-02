package org.example.project.components.terminal.conversion

import org.example.project.util.treeFiles
import org.example.project.amp.ModelFolders
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.huggingFace.HfVerify
import org.example.project.components.terminal.window.controller.huggingFace.ModelOrigins
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.onnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.builderImplement.openOnnxModel
import java.io.File
import kotlin.math.abs
import kotlin.random.Random
import vektor.tensorOf
import vektor.shape
import vektor.longs
import vektor.floats
import vektor.array
import vektor.stacked
import ai.onnxruntime.OnnxJavaType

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

        /** In words */
        val said: String get() = "$model: $name " + when {
            difference == 0.0 -> "is the same from the merged graph"
            difference.isInfinite() -> "is not comparable: another shape, other whole numbers, or NaN"
            else -> "is ${"%.1e".format(difference)} off at most from the merged graph, its largest value ${"%.1e".format(largest)}"
        }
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

    /** A value a model was given, and where it is [from] in words */
    class Given(val name: String, val tensor: OnnxTensor, val from: String)

    /** One model of the merge run: what it was [given] and what it [gave]; [problem] when it could not run */
    class Step(val model: String, val given: List<Given>, val gave: Map<String, OnnxTensor>, val problem: String? = null)

    /**
     * The models of a merge run one after another, as far as they ran. [rows] is what the merged graph takes for the same, once
     * for each row of a matrix given to a model that takes one row; [apart] says why it can't be given the same: a wire inside
     * it was given another value
     */
    class Walk(val steps: List<Step>, val rows: List<Map<String, Any>>, val apart: String? = null) {
        val problem: String? get() = steps.firstNotNullOfOrNull { it.problem }
    }

    /**
     * The models of [merged] run one after another as the merge joined them. An input has the value the set [params] of the
     * model's debugParams gives it, else what the model it is wired to gave, else one made up: noise for what is a picture or a
     * sound, tokens for a text. A matrix for a model that takes one row goes through row by row, and every step has all of them, one
     * under the other. [fileOf] has each model's file by its key. One is open at a time
     */
    fun walk(merged: MergedGraphs.Merged, fileOf: Map<String, File>, params: String? = null): Walk {
        // What the merged graph takes and what each model gave, for each row: one, until a matrix is given
        val feeds = mutableListOf(LinkedHashMap<String, Any>())
        val gave = mutableListOf(LinkedHashMap<String, Map<String, OnnxTensor>>())
        val steps = ArrayList<Step>()
        var apart: String? = null
        for (part in merged.parts) {
            val given = ArrayList<List<Given>>()
            val step = try {
                val file = fileOf[part.key] ?: error("'${part.key}' isn't there to compare with")
                if (part.outputs.isEmpty()) error("the record doesn't say what '${part.key}' became")
                val own = params?.let { part.debugParams[it] }
                opened(file) { model ->
                    val values = own?.let { DebugParams.read(it, part, params, model, file, OnnxMerges.recordOf(merged.file).parentFile) } ?: listOf(emptyMap())
                    if (values.size > 1 && values.size != feeds.size) {
                        if (feeds.size > 1) error("debugParams \"$params\" of '${part.key}' has ${values.size} rows, and a model before it ${feeds.size}")
                        repeat(values.size - 1) { feeds += LinkedHashMap(feeds.first()); gave += LinkedHashMap(gave.first()) }
                    }
                    val rows = feeds.indices.map { r ->
                        val row = ArrayList<Given>().also { given += it }
                        run(model, part, feeds[r], gave[r], values[if (values.size == 1) 0 else r], params.orEmpty(), row)
                    }
                    val wired = values.first().keys.firstOrNull { part.inputs[it]?.fromModel != null }
                    if (wired != null) apart = "$wired of '${part.key}' was given in place of what '${part.inputs.getValue(wired).fromModel}' gives, which the merged graph can't be"
                    rows.forEachIndexed { r, outputs -> gave[r][part.key] = outputs }
                    Step(part.key, given.first().mapIndexed { i, one -> if (one.from == MADE_UP) one else Given(one.name, stacked(given.map { it[i].tensor }), one.from) }, under(rows))
                }
            } catch (e: Exception) {
                val row = if (feeds.size > 1 && given.isNotEmpty()) "row ${given.size}: " else ""
                steps += Step(part.key, given.lastOrNull().orEmpty(), emptyMap(), row + (e.message ?: e.javaClass.simpleName))
                break
            }
            steps += step
        }
        return Walk(steps, feeds, apart)
    }

    /** The outputs of each row as one: every output with the rows under each other */
    private fun under(rows: List<Map<String, OnnxTensor>>): Map<String, OnnxTensor> = rows.first().mapValues { (name, _) -> stacked(rows.map { it.getValue(name) }) }

    /** What the merged graph gives for what its models took ([walk]), beside what they gave */
    fun compare(merged: MergedGraphs.Merged, fileOf: Map<String, File>): Compared = compare(merged, walk(merged, fileOf))

    fun compare(merged: MergedGraphs.Merged, walk: Walk): Compared {
        (walk.problem ?: walk.apart)?.let { return Compared(emptyList(), it) }
        val whole = try {
            opened(merged.file) { model -> under(walk.rows.map(model::run)) }
        } catch (e: Exception) {
            return Compared(emptyList(), "the merged graph failed on what its models took: ${e.message ?: e.javaClass.simpleName}")
        }
        val gave = walk.steps.associate { it.model to it.gave }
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

    /**
     * [part]'s outputs, for its [values] and otherwise what the parts before it gave where it was joined to them, [feeds] elsewhere,
     * which gets what it lacks. [given] gets what each input had, also when it fails
     */
    private fun run(
        model: onnxModel, part: MergedGraphs.Part, feeds: MutableMap<String, Any>, gave: Map<String, Map<String, OnnxTensor>>,
        values: Map<String, OnnxTensor>, params: String, given: MutableList<Given>,
    ): Map<String, OnnxTensor> {
        val joined = part.inputs.filter { (name, port) -> port.fromModel != null && name !in values }.mapValues { (name, port) ->
            gave[port.fromModel]?.get(port.fromOutput) ?: error("input $name of '${part.key}' is fed by ${port.fromOutput} of '${port.fromModel}', which gave none")
        }
        val names = model.inputs.filter { part.inputs[it.name]?.fromModel == null }
            .associate { it.name to (part.inputs[it.name]?.name ?: error("the record doesn't say what input ${it.name} of '${part.key}' became")) }
        val open = model.inputs.filter { it.name !in joined && it.name !in values }
        // An input shared with a model before it has its value already
        val shared = names.filter { (name, merged) -> name !in values && merged in feeds }.mapValues { (_, name) -> feeds.getValue(name) as OnnxTensor }
        values.keys.firstOrNull { names[it] in feeds }?.let { error("input $it of '${part.key}' is shared with a model before it, whose debugParams give its value") }
        val hints = ModelChecks.imageHints(model)
        var last: Exception? = null
        for (side in if (open.isEmpty()) listOf(null) else listOf(null) + ModelChecks.OTHER_SIDES.toList()) {
            val own = if (open.isEmpty()) emptyMap() else (if (side == null) ModelChecks.zeroFeeds(open, hints) else ModelChecks.zeroFeeds(open, hints, side))
                ?: error("'${part.key}' takes an input no value can be made up for: ${open.joinToString()}")
            val mine = own.mapValues { (name, tensor) -> shared[name] ?: noise(name, tensor as OnnxTensor) } + values
            given.clear()
            model.inputs.mapTo(given) { spec ->
                val port = part.inputs[spec.name]
                Given(spec.name, joined[spec.name] ?: mine.getValue(spec.name), when (spec.name) {
                    in values -> "debugParams $params"
                    in joined -> "${port!!.fromOutput} of ${port.fromModel}"
                    in shared -> "shared with a model before"
                    else -> MADE_UP
                })
            }
            try {
                return model.run(joined + mine).also { mine.forEach { (name, value) -> names[name]?.let { feeds[it] = value } } }
            } catch (e: Exception) {
                last = last ?: e
            }
        }
        throw IllegalStateException("'${part.key}' failed on ${if (values.isEmpty()) "the input it declares" else "its input"}: ${last?.message}", last)
    }

    /** Values that tell two graphs apart, which zeros may not; what a model takes only certain values of (a mask, a scale, positions) stays */
    private fun noise(name: String, tensor: OnnxTensor): OnnxTensor {
        val lower = name.lowercase()
        val random = Random(name.hashCode())
        val shape = tensor.info.shape
        return when (val data = tensor.array()) {
            is FloatArray -> if (listOf("mask", "speed", "scale").any { it in lower }) tensor else tensorOf(FloatArray(data.size) { random.nextFloat() }, *shape)
            is LongArray -> if ("input_ids" in lower) tensorOf(LongArray(data.size) { random.nextLong(1, MOST_TOKEN) }, *shape) else tensor
            is IntArray -> if ("input_ids" in lower) tensorOf(IntArray(data.size) { random.nextInt(1, MOST_TOKEN.toInt()) }, *shape) else tensor
            else -> tensor
        }
    }

    internal fun difference(model: String, name: String, theirs: OnnxTensor, ours: OnnxTensor): Output {
        if (theirs.shape != ours.shape) return Output(model, name, Double.POSITIVE_INFINITY, 0.0)
        // Whole numbers are compared as they are: a float would round them
        if (theirs.info.type == OnnxJavaType.INT64 && ours.info.type == OnnxJavaType.INT64) return Output(model, name, if (theirs.longs().contentEquals(ours.longs())) 0.0 else Double.POSITIVE_INFINITY, 0.0)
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
    private const val MADE_UP = "made up"
}
