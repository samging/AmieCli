package vektor

import ai.onnxruntime.OnnxTensor

/**
 * What the models of a merged graph took and gave, run one after another on a set of its record's debugParams: what [debug]
 * answers. Printed, it reads as `vektor group debug` does:
 *
 * ```kotlin
 * val seen = debug(params = "one", groupedGraph = "dummy-chain")
 * println(seen)
 * check(seen.passed) { seen.problems }
 * println(seen["left"].gave.getValue("features").floats().toList())
 * ```
 */
class GraphDebug internal constructor(
    /** The name of the merged graph */
    val graph: String,
    /** The name of the set of debugParams */
    val params: String,
    /** The models in the order they ran; one that failed is the last */
    val steps: List<Step>,
    /** What went wrong, a line each: a model that failed, NaN or infinite values, a merged graph that answers otherwise than its models */
    val problems: List<String>,
    private val text: String,
) {
    /** One model: what its inputs were [given] and its outputs [gave], by their names in the model itself; a matrix run row by row is one tensor */
    class Step internal constructor(val model: String, val given: Map<String, OnnxTensor>, val gave: Map<String, OnnxTensor>)

    /** Whether nothing went wrong */
    val passed: Boolean get() = problems.isEmpty()

    /** The step of [model], by its name in the record */
    operator fun get(model: String): Step = steps.firstOrNull { it.model == model }
        ?: throw IllegalArgumentException("no step '$model' in '$graph', only ${steps.joinToString { it.model }}")

    override fun toString(): String = text
}
