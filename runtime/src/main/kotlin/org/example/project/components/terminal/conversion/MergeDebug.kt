package org.example.project.components.terminal.conversion

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.longOrNull
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.PhotoInput
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds
import vektor.InteractionModel
import vektor.TensorSpec
import vektor.floats
import vektor.isFloat
import vektor.line
import vektor.shape
import java.io.File
import kotlin.math.abs

/**
 * A merge run model by model on the inputs written into its record, so what goes over each wire is seen:
 *
 * ```
 * "right": { …, "debugParams": { "one": [[3, 0, 2.5]], "two": { "features": [0, 1, 0] } } }
 * ```
 * A set is a list with the value of each input in the record's order (null for one left to the merge), or an object by the
 * inputs' names. What a set doesn't give comes over its wire, else it is made up: `"one": []` makes all of it up.
 */
object MergeDebug {
    /** The names of the sets of [merged], each with the models that have it */
    fun sets(merged: MergedGraphs.Merged): Map<String, List<String>> =
        merged.parts.flatMap { p -> p.debugParams.keys.map { it to p.key } }.groupBy({ it.first }, { it.second })

    /** What the models gave for the set, and the merged graph beside them */
    class Run(val walk: MergeChecks.Walk, val compared: MergeChecks.Compared)

    fun run(merged: MergedGraphs.Merged, params: String, fileOf: Map<String, File>): Run {
        require(params in sets(merged)) {
            "'${merged.name}' has no debugParams \"$params\"" + sets(merged).keys.let { if (it.isEmpty()) "; a model of ${OnnxMerges.recordOf(merged.file).path} takes them: \"debugParams\": { \"$params\": [] }" else ", only ${it.joinToString { s -> "\"$s\"" }}" }
        }
        val walk = MergeChecks.walk(merged, fileOf, params)
        return Run(walk, MergeChecks.compare(merged, walk))
    }

    /** How a tensor is said: its type, sizes and first values, and what is wrong with them */
    fun said(tensor: OnnxTensor): String = tensor.line() + (broken(tensor)?.let { "  <- $it" } ?: "")

    /** NaN or infinite numbers in [tensor], in words; null when there are none */
    fun broken(tensor: OnnxTensor): String? {
        if (!tensor.isFloat) return null
        val values = tensor.floats()
        val nan = values.count { it.isNaN() }
        val infinite = values.count { it.isInfinite() }
        return listOfNotNull("$nan of ${values.size} are NaN".takeIf { nan > 0 }, "$infinite of ${values.size} are infinite".takeIf { infinite > 0 }).joinToString(", ").ifEmpty { null }
    }
}

/** The values of a set of debugParams as the tensors a model takes */
internal object DebugParams {
    fun read(set: JsonElement, part: MergedGraphs.Part, name: String, model: InteractionModel, file: File, beside: File): Map<String, OnnxTensor> {
        val where = "debugParams \"$name\" of '${part.key}'"
        val inputs = model.inputs.associateBy { it.name }
        // The record has them in the graph's order, which is how it is read
        val order = part.inputs.keys.filter { it in inputs }.ifEmpty { inputs.keys }.toList()
        val values: Map<String, JsonElement> = when {
            set is JsonObject -> set.also { s -> (s.keys - inputs.keys).firstOrNull()?.let { throw IllegalArgumentException("$where: it has no input $it; it takes ${order.joinToString()}") } }
            set !is JsonArray -> throw IllegalArgumentException("$where is no list of values and no { \"input\": values }")
            set.isEmpty() -> emptyMap()
            // One input: its values may be written without a list around them
            order.size == 1 -> mapOf(order.single() to (set.singleOrNull() ?: set))
            set.size > order.size -> throw IllegalArgumentException("$where has ${set.size} values, it takes ${order.size}: ${order.joinToString()}")
            else -> order.zip(set).toMap()
        }
        return values.filterValues { it !is JsonNull }.mapValues { (input, value) -> tensor(value, inputs.getValue(input), "$where, $input", part.key, file, beside) }
    }

    private fun tensor(value: JsonElement, spec: TensorSpec, what: String, model: String, file: File, beside: File): OnnxTensor {
        if (value is JsonPrimitive && value.isString) {
            val picture = File(value.content).let { if (it.isAbsolute) it else File(beside, value.content) }
            require(picture.isFile) { "$what: no file ${picture.path}" }
            require(PhotoInput.takes(listOf(spec))) { "$what takes ${spec.type} ${spec.shape}, not a picture; give it numbers" }
            return PhotoInput.feeds(model, picture, listOf(spec), file, ImportedModels.homesOf(file, null)).getValue(spec.name) as OnnxTensor
        }
        val numbers = ArrayList<JsonPrimitive>()
        val written = nested(value, numbers, what)
        val shape = shapeFor(written, numbers.size.toLong(), spec.shape, what)
        val floats = spec.type?.contains("float") != false
        // Whole numbers are read as they are: a double would round the large ones
        val data: Any = if (floats) FloatArray(numbers.size) { i -> number(numbers[i], what).toFloat() }
            else LongArray(numbers.size) { i -> numbers[i].longOrNull ?: numbers[i].booleanOrNull?.let { if (it) 1L else 0L } ?: throw IllegalArgumentException("$what takes ${spec.type}: ${numbers[i]} is no whole number") }
        return OrtFeeds.tensor(data, shape, typeOf(spec.type), what)
    }

    private fun typeOf(type: String?): OnnxJavaType? = when (type) {
        null, "float32" -> OnnxJavaType.FLOAT
        "float64" -> OnnxJavaType.DOUBLE
        else -> OnnxJavaType.entries.firstOrNull { it.name.equals(type, true) } ?: throw IllegalArgumentException("a value of $type can't be written as numbers")
    }

    private fun number(value: JsonPrimitive, what: String): Double = value.doubleOrNull ?: value.booleanOrNull?.let { if (it) 1.0 else 0.0 }
        ?: throw IllegalArgumentException("$what takes numbers, ${value.contentOrNull ?: "null"} is none")

    /** The numbers of [value] put into [into], and the sizes its lists have */
    private fun nested(value: JsonElement, into: MutableList<JsonPrimitive>, what: String): List<Long> = when (value) {
        is JsonPrimitive -> { into += value; emptyList() }
        is JsonArray -> {
            val inner = value.map { nested(it, into, what) }.distinct()
            require(inner.size <= 1) { "$what: its rows are not all of one length" }
            listOf(value.size.toLong()) + inner.firstOrNull().orEmpty()
        }
        else -> throw IllegalArgumentException("$what takes numbers in lists")
    }

    /** The sizes for [count] values written as [written]: as they are when the model takes that, else the declared ones filled in */
    private fun shapeFor(written: List<Long>, count: Long, declared: List<Long>?, what: String): LongArray {
        if (declared == null || declared.size == written.size && declared.zip(written).all { (d, w) -> d <= 0 || d == w }) return written.toLongArray()
        var shape = declared
        // A batch left open is one
        if (shape.count { it <= 0 } > 1 && shape.first() <= 0) shape = listOf(1L) + shape.drop(1)
        val known = shape.filter { it > 0 }.fold(1L) { a, b -> a * b }
        val open = shape.count { it <= 0 }
        require(open <= 1 && (if (open == 0) known == count else count % known == 0L)) {
            "$what takes ${declared.map { if (it > 0) "$it" else "any" }.joinToString(", ", "[", "]")}, " +
                "not $count value${if (count == 1L) "" else "s"}" + if (written.size > 1) " written as $written" else ""
        }
        return LongArray(shape.size) { if (shape[it] > 0) shape[it] else count / known }
    }
}

/**
 * The rules a person wrote into the record of a merge for its models' outputs, which its check holds them to:
 *
 * ```
 * "right": { …, "checkRules": { "a probability": { "output": "scores", "min": 0, "max": 1, "sum": 1 },
 *                               "the second wins": { "params": "one", "argmax": 1 } } }
 * ```
 * `output` may be left out when the model has one, `params` names the debugParams it is run on (made-up input without it), and
 * the rest is what must hold: `min` and `max` of every value, `sum` and `argmax` along the last size, `shape` (null for any size)
 * and `equals`, the values themselves. `tolerance` is how far off a `sum` or `equals` may be, 0.001 unless given.
 */
object MergeRules {
    /** A rule of [model] called [name]: [problem] is what doesn't hold, null when it does */
    data class Result(val model: String, val name: String, val problem: String?)

    private val CONDITIONS = listOf("min", "max", "sum", "argmax", "shape", "equals")
    private val KEYS = CONDITIONS + listOf("output", "params", "tolerance")

    /** Every rule of [merged] held against its models, which are run once for each set of params; [plain] is the run on made-up input */
    fun check(merged: MergedGraphs.Merged, fileOf: Map<String, File>, plain: MergeChecks.Walk): List<Result> {
        val walks = HashMap<String?, MergeChecks.Walk>().apply { put(null, plain) }
        return merged.parts.flatMap { part ->
            part.checkRules.map { (name, rule) ->
                Result(part.key, name, try {
                    val said = rule as? JsonObject ?: throw IllegalArgumentException("it is no { \"min\": 0, … }")
                    (said.keys - KEYS.toSet()).firstOrNull()?.let { throw IllegalArgumentException("\"$it\" is nothing a rule has; it has ${KEYS.joinToString()}") }
                    require(CONDITIONS.any { it in said }) { "it says nothing that must hold: ${CONDITIONS.joinToString()}" }
                    val params = (said["params"] as? JsonPrimitive)?.contentOrNull
                    require(params == null || params in MergeDebug.sets(merged)) { "no debugParams \"$params\" in the record" }
                    val walk = walks.getOrPut(params) { MergeChecks.walk(merged, fileOf, params) }
                    val step = walk.steps.firstOrNull { it.model == part.key } ?: throw IllegalArgumentException("it was not reached: ${walk.problem}")
                    step.problem?.let { throw IllegalArgumentException(it) }
                    holds(said, step.gave)
                } catch (e: IllegalArgumentException) {
                    e.message
                })
            }
        }
    }

    private fun holds(rule: JsonObject, gave: Map<String, OnnxTensor>): String? {
        val asked = (rule["output"] as? JsonPrimitive)?.contentOrNull
        val output = asked ?: gave.keys.singleOrNull() ?: throw IllegalArgumentException("it needs \"output\", one of ${gave.keys.joinToString()}")
        val tensor = gave[output] ?: throw IllegalArgumentException("no output $output, it gives ${gave.keys.joinToString()}")
        fun number(key: String) = rule[key]?.let { (it as? JsonPrimitive)?.takeIf { p -> !p.isString }?.doubleOrNull ?: throw IllegalArgumentException("\"$key\" takes a number") }
        val tolerance = number("tolerance") ?: TOLERANCE
        val values = tensor.floats()
        rule["shape"]?.let { wanted ->
            val sizes = (wanted as? JsonArray ?: throw IllegalArgumentException("\"shape\" takes a list of sizes")).map { (it as? JsonPrimitive)?.longOrNull }
            if (sizes.size != tensor.shape.size || sizes.zip(tensor.shape).any { (w, s) -> w != null && w != s }) return "$output is ${tensor.shape}, not ${sizes.map { it ?: "any" }}"
        }
        MergeDebug.broken(tensor)?.let { return "$output: $it" }
        // A float beside the number as it was written: 0.1f is not 0.1
        number("min")?.let { min -> values.firstOrNull { it < min.toFloat() }?.let { return "$output has $it, under $min" } }
        number("max")?.let { max -> values.firstOrNull { it > max.toFloat() }?.let { return "$output has $it, over $max" } }
        val row = tensor.shape.lastOrNull()?.toInt()?.coerceAtLeast(1) ?: 1
        val rows = values.indices.step(row).map { values.copyOfRange(it, it + row) }
        number("sum")?.let { sum -> rows.map { r -> r.sumOf { it.toDouble() } }.firstOrNull { abs(it - sum) > tolerance }?.let { return "$output sums to ${"%.6g".format(it)}, not $sum" } }
        rule["argmax"]?.let { wanted ->
            val best = rows.map { r -> r.indices.maxBy { r[it] }.toLong() }
            val each = (wanted as? JsonArray ?: listOf(wanted)).map { (it as? JsonPrimitive)?.longOrNull ?: throw IllegalArgumentException("\"argmax\" takes a position, or a list of one for each row") }
            if (best != if (each.size == 1) List(rows.size) { _ -> each.single() } else each) return "$output is largest at ${best.joinToString()}, not ${each.joinToString()}"
        }
        rule["equals"]?.let { wanted ->
            val flat = ArrayList<Double>()
            fun flatten(e: JsonElement) { if (e is JsonArray) e.forEach(::flatten) else flat += (e as? JsonPrimitive)?.doubleOrNull ?: throw IllegalArgumentException("\"equals\" takes numbers") }
            flatten(wanted)
            if (flat.size != values.size) return "$output has ${values.size} values, not ${flat.size}"
            flat.indices.firstOrNull { abs(flat[it] - values[it]) > tolerance }?.let { return "$output is ${values[it]} at $it, not ${flat[it]}" }
        }
        return null
    }

    private const val TOLERANCE = 1e-3
}
