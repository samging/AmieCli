package org.example.project.components.terminal.window.controller.modelLoaders

import ai.onnxruntime.NodeInfo
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.TensorInfo
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.DoubleBuffer
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.nio.ShortBuffer

/**
 * Feeds of the type a session declares. A script, the check and the chat make floats and longs; a session may take
 * float16 or bfloat16 (a q4f16 export, Phi-3's GenAI builds), float64, int32 or int64, and ONNX Runtime refuses a feed
 * of another type ("Unexpected input data type"). [tensor] converts the values to the declared type first.
 */
object OrtFeeds {
    /** The element type [input] of [inputs] declares; null when it is not a tensor or not declared */
    fun declared(inputs: Map<String, NodeInfo>, input: String): OnnxJavaType? = (inputs[input]?.info as? TensorInfo)?.type

    /**
     * [values] (a FloatArray, LongArray, IntArray, DoubleArray, ByteArray or BooleanArray) as a tensor of [shape] in [type], the
     * type the session declares for it; null [type] keeps the values' own. Float to float16 and bfloat16 rounds to
     * nearest; a float given where an integer is declared is refused rather than cut
     */
    fun tensor(values: Any, shape: LongArray, type: OnnxJavaType?, what: String = "the input"): OnnxTensor {
        val env = OrtSessions.env
        return when (type) {
            OnnxJavaType.FLOAT16, OnnxJavaType.BFLOAT16 -> {
                val floats = floatsOf(values, what)
                val half = ShortArray(floats.size) { i -> if (type == OnnxJavaType.FLOAT16) java.lang.Float.floatToFloat16(floats[i]) else bfloat16(floats[i]) }
                OnnxTensor.createTensor(env, direct(half), shape, type)
            }
            OnnxJavaType.FLOAT -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floatsOf(values, what)), shape)
            OnnxJavaType.DOUBLE -> OnnxTensor.createTensor(env, DoubleBuffer.wrap(when (values) {
                is DoubleArray -> values
                else -> floatsOf(values, what).let { f -> DoubleArray(f.size) { f[it].toDouble() } }
            }), shape)
            OnnxJavaType.INT64 -> OnnxTensor.createTensor(env, LongBuffer.wrap(longsOf(values, what)), shape)
            OnnxJavaType.INT32 -> OnnxTensor.createTensor(env, IntBuffer.wrap(when (values) {
                is IntArray -> values
                else -> longsOf(values, what).let { l -> IntArray(l.size) { l[it].toInt() } }
            }), shape)
            OnnxJavaType.UINT8, OnnxJavaType.INT8 -> {
                val range = if (type == OnnxJavaType.UINT8) 0L..255L else -128L..127L
                val bytes = values as? ByteArray ?: longsOf(values, what).let { l ->
                    ByteArray(l.size) { i -> l[i].also { require(it in range) { "$what takes numbers from ${range.first} to ${range.last}, and was given $it" } }.toByte() }
                }
                OnnxTensor.createTensor(env, ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes).rewind(), shape, type)
            }
            OnnxJavaType.BOOL -> {
                val bools = when (values) {
                    is BooleanArray -> values
                    else -> longsOf(values, what).let { l -> BooleanArray(l.size) { l[it] != 0L } }
                }
                val bytes = ByteBuffer.allocateDirect(bools.size).order(ByteOrder.nativeOrder())
                bools.forEach { bytes.put(if (it) 1 else 0) }
                bytes.rewind()
                OnnxTensor.createTensor(env, bytes, shape, OnnxJavaType.BOOL)
            }
            else -> when (values) {
                is FloatArray -> OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)
                is LongArray -> OnnxTensor.createTensor(env, LongBuffer.wrap(values), shape)
                is IntArray -> OnnxTensor.createTensor(env, IntBuffer.wrap(values), shape)
                is DoubleArray -> OnnxTensor.createTensor(env, DoubleBuffer.wrap(values), shape)
                is BooleanArray -> tensor(values, shape, OnnxJavaType.BOOL, what)
                else -> throw IllegalArgumentException("$what: a ${values.javaClass.simpleName} can't be a tensor")
            }
        }
    }

    /** An empty tensor of [shape] (one of its sizes 0) in [type]: a decoder's KV cache before anything is kept */
    fun empty(shape: LongArray, type: OnnxJavaType?): OnnxTensor {
        require(shape.any { it == 0L }) { "an empty tensor has a size 0" }
        return OnnxTensor.createTensor(OrtSessions.env, ByteBuffer.allocateDirect(0).order(ByteOrder.nativeOrder()), shape, type ?: OnnxJavaType.FLOAT)
    }

    /** A float's bfloat16, rounded to nearest even; NaN stays NaN */
    internal fun bfloat16(value: Float): Short {
        val bits = java.lang.Float.floatToRawIntBits(value)
        if (value.isNaN()) return ((bits ushr 16) or 0x40).toShort()
        val rounded = bits + 0x7FFF + ((bits ushr 16) and 1)
        return (rounded ushr 16).toShort()
    }

    private fun direct(values: ShortArray): ShortBuffer {
        val buffer = ByteBuffer.allocateDirect(values.size * 2).order(ByteOrder.nativeOrder()).asShortBuffer()
        buffer.put(values)
        buffer.rewind()
        return buffer
    }

    private fun floatsOf(values: Any, what: String): FloatArray = when (values) {
        is FloatArray -> values
        is DoubleArray -> FloatArray(values.size) { values[it].toFloat() }
        is LongArray -> FloatArray(values.size) { values[it].toFloat() }
        is IntArray -> FloatArray(values.size) { values[it].toFloat() }
        is BooleanArray -> FloatArray(values.size) { if (values[it]) 1f else 0f }
        else -> throw IllegalArgumentException("$what: a ${values.javaClass.simpleName} can't be a float tensor")
    }

    private fun longsOf(values: Any, what: String): LongArray = when (values) {
        is LongArray -> values
        is IntArray -> LongArray(values.size) { values[it].toLong() }
        is BooleanArray -> LongArray(values.size) { if (values[it]) 1L else 0L }
        is FloatArray, is DoubleArray -> throw IllegalArgumentException("$what takes whole numbers (int32 or int64), and was given floats")
        else -> throw IllegalArgumentException("$what: a ${values.javaClass.simpleName} can't be an integer tensor")
    }
}
