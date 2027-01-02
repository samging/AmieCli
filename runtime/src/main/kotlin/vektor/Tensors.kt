@file:JvmName("Tensors")

package vektor

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxValue
import ai.onnxruntime.OrtEnvironment
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.DoubleBuffer
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer

// A model's numbers are ONNX Runtime's own tensors (OnnxTensor, the C++ library's Ort::Value), whatever engine ran it. There
// is no tensor class here: these functions make one in a line and read one as an array

/**
 * One tensor a model takes or gives, as far as the model says: [shape] has -1 for a size it leaves open and is null
 * when the model doesn't say (a TorchScript model before its first run), [type] is `float32`, `int64` and so on, null
 * when unknown.
 */
data class TensorSpec(val name: String, val shape: List<Long>?, val type: String?) {
    override fun toString(): String = "$name ${type ?: "?"} ${shape?.joinToString(", ", "[", "]") ?: "[?]"}"
}

/**
 * [values] as a tensor of [shape], for `run(mapOf("name" to tensorOf(values, 2, 3)))`; no shape is one row of them. Its values
 * are freed with it; `use { }` or `close()` also frees the hundred bytes the C++ library keeps of each
 */
fun tensorOf(values: FloatArray, vararg shape: Long): OnnxTensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(values), shapeOr(shape, values.size))
fun tensorOf(values: LongArray, vararg shape: Long): OnnxTensor = OnnxTensor.createTensor(environment, LongBuffer.wrap(values), shapeOr(shape, values.size))
fun tensorOf(values: IntArray, vararg shape: Long): OnnxTensor = OnnxTensor.createTensor(environment, IntBuffer.wrap(values), shapeOr(shape, values.size))
fun tensorOf(values: DoubleArray, vararg shape: Long): OnnxTensor = OnnxTensor.createTensor(environment, DoubleBuffer.wrap(values), shapeOr(shape, values.size))

/** Its sizes, outermost first */
val OnnxTensor.shape: List<Long> get() = info.shape.toList()

/** A copy of its values as floats, whatever their type; a text tensor has none */
fun OnnxTensor.floats(): FloatArray = when (val data = array()) {
    is FloatArray -> data
    is LongArray -> FloatArray(data.size) { data[it].toFloat() }
    is IntArray -> FloatArray(data.size) { data[it].toFloat() }
    is DoubleArray -> FloatArray(data.size) { data[it].toFloat() }
    is ByteArray -> FloatArray(data.size) { byte(data[it]).toFloat() }
    is BooleanArray -> FloatArray(data.size) { if (data[it]) 1f else 0f }
    else -> throw IllegalStateException("a $typeName tensor has no numbers")
}

/** A copy of its values as longs, a float cut to its whole part */
fun OnnxTensor.longs(): LongArray = when (val data = array()) {
    is LongArray -> data
    is IntArray -> LongArray(data.size) { data[it].toLong() }
    is ByteArray -> LongArray(data.size) { byte(data[it]).toLong() }
    else -> floats().let { f -> LongArray(f.size) { f[it].toLong() } }
}

private val environment: OrtEnvironment get() = OrtEnvironment.getEnvironment()

private fun shapeOr(shape: LongArray, size: Int): LongArray = if (shape.isEmpty()) longArrayOf(1L, size.toLong()) else shape

private fun OnnxTensor.byte(value: Byte): Int = if (info.type == OnnxJavaType.UINT8) value.toInt() and 0xff else value.toInt()

/** How many values it has */
internal val OnnxTensor.count: Int get() = Math.toIntExact(info.shape.fold(1L) { a, b -> a * b })

/** `float32`, `int64` and so on, as a [TensorSpec] says it */
internal val OnnxTensor.typeName: String get() = info.type.typeName
internal val OnnxJavaType.typeName: String get() = when (this) {
    OnnxJavaType.FLOAT -> "float32"
    OnnxJavaType.DOUBLE -> "float64"
    else -> name.lowercase()
}

internal val OnnxTensor.isFloat: Boolean get() = info.type in FLOATS
private val FLOATS = setOf(OnnxJavaType.FLOAT, OnnxJavaType.DOUBLE, OnnxJavaType.FLOAT16, OnnxJavaType.BFLOAT16)

/**
 * A copy of its values in the array of their type: a FloatArray (also of float16 and bfloat16, which Java has no numbers for),
 * DoubleArray, LongArray, IntArray (also of int16), ByteArray, BooleanArray or, of a text tensor, an Array of String
 */
internal fun OnnxTensor.array(): Any = when (info.type) {
    OnnxJavaType.FLOAT, OnnxJavaType.FLOAT16, OnnxJavaType.BFLOAT16 -> floatBuffer.let { b -> b.whole { b.array() } ?: FloatArray(b.remaining()).also { b.get(it) } }
    OnnxJavaType.DOUBLE -> doubleBuffer.let { b -> b.whole { b.array() } ?: DoubleArray(b.remaining()).also { b.get(it) } }
    OnnxJavaType.INT64 -> longBuffer.let { b -> b.whole { b.array() } ?: LongArray(b.remaining()).also { b.get(it) } }
    OnnxJavaType.INT32 -> intBuffer.let { b -> b.whole { b.array() } ?: IntArray(b.remaining()).also { b.get(it) } }
    OnnxJavaType.INT16 -> shortBuffer.let { b -> IntArray(b.remaining()) { b.get(it).toInt() } }
    OnnxJavaType.INT8, OnnxJavaType.UINT8 -> byteBuffer.let { b -> ByteArray(b.remaining()).also { b.get(it) } }
    OnnxJavaType.BOOL -> byteBuffer.let { b -> BooleanArray(b.remaining()) { b.get(it) != 0.toByte() } }
    OnnxJavaType.STRING -> texts(value).toTypedArray()
    else -> throw IllegalStateException("a $typeName tensor can't be read")
}

/** ONNX Runtime hands its values out as a copy on the heap: that array itself, when it is all of the buffer */
private inline fun <T : Any> Buffer.whole(array: () -> T): T? = if (hasArray() && arrayOffset() == 0 && position() == 0 && limit() == capacity()) array() else null

private fun texts(value: Any?): List<String> = if (value is Array<*>) value.flatMap(::texts) else listOf(value.toString())

/** A copy that outlives what made this one: its values are in Java's memory, not in the run's */
internal fun OnnxTensor.copy(): OnnxTensor {
    if (info.type == OnnxJavaType.STRING) return textTensor(texts(value), info.shape)
    val bytes = byteBuffer
    val own = ByteBuffer.allocateDirect(bytes.remaining()).order(ByteOrder.nativeOrder()).put(bytes).rewind()
    return OnnxTensor.createTensor(environment, own, info.shape, info.type)
}

/** [rows] as one tensor, one under the other along their first size */
internal fun stacked(rows: List<OnnxTensor>): OnnxTensor {
    if (rows.size == 1) return rows.single()
    val first = rows.first()
    val rest = first.shape.drop(1)
    rows.firstOrNull { it.info.type != first.info.type || it.shape.drop(1) != rest }
        ?.let { throw IllegalArgumentException("its rows don't go under each other: one is ${first.shape}, another ${it.shape}") }
    val shape = longArrayOf(rows.sumOf { it.shape.firstOrNull() ?: 1L }) + rest
    if (first.info.type == OnnxJavaType.STRING) return textTensor(rows.flatMap { texts(it.value) }, shape)
    val parts = rows.map { it.byteBuffer }
    val all = ByteBuffer.allocateDirect(parts.sumOf { it.remaining() }).order(ByteOrder.nativeOrder())
    parts.forEach(all::put)
    return OnnxTensor.createTensor(environment, all.rewind(), shape, first.info.type)
}

internal fun textTensor(texts: List<String>, shape: LongArray): OnnxTensor = OnnxTensor.createTensor(environment, texts.toTypedArray(), shape)

/** What [read] makes of a model's outputs, which are closed after it */
internal inline fun <T> Map<String, OnnxTensor>.reading(read: (Map<String, OnnxTensor>) -> T): T = try { read(this) } finally { OnnxValue.close(this) }

/** `float32 [1, 2]: 0.12, 0.88`, the first ten values: how a tensor is said on the console */
internal fun OnnxTensor.line(): String {
    val values = when (val data = array()) {
        is Array<*> -> data.take(10).joinToString()
        else -> floats().take(10).joinToString()
    }
    return "$typeName $shape: $values${if (count > 10) " …" else ""}"
}
