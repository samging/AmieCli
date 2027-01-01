package org.example.project.components.terminal.window.controller.modelLoaders

import java.io.ByteArrayOutputStream
import java.io.File

/**
 * A text model's graph that can give the scores of its last token alone. An export gives a row of them for every token
 * it reads, 262,144 numbers a token for a Gemma, and of a prompt only the last is ever used: making the rest took most
 * of the time of a long one on the GPU. [of] puts a Slice before the layer that makes them, where the slice starts being
 * an input of its own, [FROM], that says 0 when nobody feeds it: run as ever, the model gives every row as before.
 *
 * It is the graph that is changed, in memory: the file stays as it is, and so do the weights beside it.
 */
internal object OnnxLastScores {
    /** The input: the first token whose scores are wanted, -1 for the last alone */
    const val FROM = "vektor.scores_from"
    private const val END = "vektor.scores_end"
    private const val AXIS = "vektor.scores_axis"
    private const val HIDDEN = "vektor.scores_of"
    private const val SCORES = "logits"

    /** The layers that make scores of what a model thinks, one row for a row */
    private val heads = setOf("MatMul", "MatMulNBits")

    /** What may stand between such a layer and the output: each number by itself */
    private val each = setOf("Cast", "Mul", "Div", "Add", "Tanh", "Identity")

    /** A graph with its weights inside is read into memory as a whole: none bigger than this */
    private const val MOST = 64L * 1024 * 1024

    /** The graph of [file] with the input [FROM]; null for one that is no text model of a kind known here, or too big */
    fun of(file: File): ByteArray? = if (!file.isFile || file.length() > MOST) null else runCatching { of(file.readBytes()) }.getOrNull()

    internal fun of(model: ByteArray): ByteArray? {
        val fields = fields(model)
        val format = fields.firstOrNull { it.number == 1 }?.value ?: return null
        val operators = fields.filter { it.number == 8 }.map { fields(it.bytes(model)).let { set -> set.text(1) to set.firstOrNull { f -> f.number == 2 }?.value } }
            .firstOrNull { (domain, _) -> domain.isNullOrEmpty() || domain == "ai.onnx" }?.second ?: return null
        // From these on an input may have a value of its own, and Slice takes its bounds as inputs
        if (format < 4 || operators < 10) return null
        val at = fields.singleOrNull { it.number == 7 } ?: return null
        val graph = at.bytes(model)
        val parts = fields(graph)
        if (parts.none { it.number == 11 && fields(it.bytes(graph)).text(1).orEmpty().startsWith("past") }) return null
        val nodes = parts.filter { it.number == 1 }.map { part -> Node(part, fields(part.bytes(graph))) }
        val makers = HashMap<String, Node>()
        nodes.forEach { node -> node.outputs.forEach { makers[it] = node } }

        // From the scores back to the layer that makes them
        val past = mutableSetOf(SCORES)
        var head = makers[SCORES] ?: return null
        while (head.type in each) {
            val from = head.inputs.filter { it in makers }.singleOrNull() ?: return null
            past += from
            head = makers.getValue(from)
        }
        if (head.type !in heads) return null
        val hidden = head.inputs.firstOrNull()?.takeIf { it in makers } ?: return null

        val changed = Writer()
        for (part in parts) {
            when {
                part == head.part -> {
                    changed.message(1) { text(1, hidden); text(1, FROM); text(1, END); text(1, AXIS); text(2, HIDDEN); text(3, HIDDEN); text(4, "Slice") }
                    val own = part.bytes(graph)
                    var first = true
                    changed.message(1) { fields(own).forEach { f -> if (f.number == 1 && first) { first = false; text(1, HIDDEN) } else copy(own, f) } }
                }
                // Shapes said in advance of what may be one row now
                part.number == 13 && fields(part.bytes(graph)).text(1) in past -> Unit
                else -> changed.copy(graph, part)
            }
        }
        listOf(FROM to 0L, END to Long.MAX_VALUE, AXIS to 1L).forEach { (name, value) ->
            changed.message(5) { number(1, 1); number(2, INT64); packed(7, value); text(8, name) }
        }
        changed.message(11) { text(1, FROM); message(2) { message(1) { number(1, INT64); message(2) { message(1) { number(1, 1) } } } } }

        return Writer().apply { fields.forEach { if (it == at) bytes(7, changed.toByteArray()) else copy(model, it) } }.toByteArray()
    }

    private const val INT64 = 7L

    private class Node(val part: Field, private val fields: List<Field>) {
        val inputs = fields.texts(1)
        val outputs = fields.texts(2)
        val type = fields.text(4).orEmpty()
    }

    /** A field of a protobuf message: where it is in it, its tag too, and its number when it is one */
    private class Field(val number: Int, val from: Int, val start: Int, val end: Int, val value: Long, private val whole: ByteArray) {
        fun bytes(of: ByteArray): ByteArray = of.copyOfRange(start, end)
        val text: String get() = String(whole, start, end - start, Charsets.UTF_8)
    }

    private fun List<Field>.texts(number: Int) = filter { it.number == number }.map { it.text }
    private fun List<Field>.text(number: Int) = firstOrNull { it.number == number }?.text

    private fun fields(message: ByteArray): List<Field> = buildList {
        var at = 0
        fun varint(): Long {
            var value = 0L
            var shift = 0
            while (true) {
                val b = message[at++].toInt()
                value = value or ((b and 0x7F).toLong() shl shift)
                if (b and 0x80 == 0) return value
                shift += 7
                require(shift < 70) { "a number is too long" }
            }
        }
        while (at < message.size) {
            val from = at
            val tag = varint()
            val start: Int
            var value = 0L
            when (val kind = (tag and 7).toInt()) {
                0 -> { start = at; value = varint() }
                1 -> { start = at; at += 8 }
                2 -> { val length = varint(); start = at; require(length in 0..message.size - at) { "a field runs past the end" }; at += length.toInt() }
                5 -> { start = at; at += 4 }
                else -> throw IllegalArgumentException("unsupported protobuf wire type $kind")
            }
            require(at <= message.size) { "a field runs past the end" }
            add(Field((tag ushr 3).toInt(), from, start, at, value, message))
        }
    }

    private class Writer {
        private val out = ByteArrayOutputStream()
        private fun varint(value: Long) {
            var v = value
            while (v and 0x7F.inv() != 0L) { out.write(((v and 0x7F) or 0x80).toInt()); v = v ushr 7 }
            out.write(v.toInt())
        }
        fun number(field: Int, value: Long) { varint(field.toLong() shl 3); varint(value) }
        fun bytes(field: Int, value: ByteArray) { varint((field.toLong() shl 3) or 2); varint(value.size.toLong()); out.write(value) }
        fun text(field: Int, value: String) = bytes(field, value.toByteArray())
        fun packed(field: Int, value: Long) = bytes(field, Writer().apply { varint(value) }.toByteArray())
        fun message(field: Int, fill: Writer.() -> Unit) = bytes(field, Writer().apply(fill).toByteArray())
        fun copy(of: ByteArray, field: Field) = out.write(of, field.from, field.end - field.from)
        fun toByteArray(): ByteArray = out.toByteArray()
    }
}
