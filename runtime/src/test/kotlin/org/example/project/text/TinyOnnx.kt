package org.example.project.text

import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** An ONNX graph written by hand: just enough of its protobuf for the few operators the tests' models are made of */
internal class TinyOnnx(private val opset: Long = 17) {
    private val graph = Proto()

    class Proto {
        val out = ByteArrayOutputStream()
        private fun varint(value: Long) { var v = value; while (v and 0x7F.inv() != 0L) { out.write(((v and 0x7F) or 0x80).toInt()); v = v ushr 7 }; out.write(v.toInt()) }
        fun int(field: Int, value: Long) = apply { varint((field.toLong() shl 3)); varint(value) }
        fun bytes(field: Int, value: ByteArray) = apply { varint((field.toLong() shl 3) or 2); varint(value.size.toLong()); out.write(value) }
        fun text(field: Int, value: String) = bytes(field, value.toByteArray())
        fun of(field: Int, fill: Proto.() -> Unit) = bytes(field, Proto().apply(fill).out.toByteArray())
    }

    private fun value(field: Int, name: String, type: Long, shape: List<Any>) = apply {
        graph.of(field) { text(1, name); of(2) { of(1) { int(1, type); of(2) { shape.forEach { d -> of(1) { if (d is String) text(2, d) else int(1, (d as Number).toLong()) } } } } } }
    }
    fun input(name: String, type: Long, vararg shape: Any) = value(11, name, type, shape.toList())
    fun output(name: String, type: Long, vararg shape: Any) = value(12, name, type, shape.toList())

    fun node(op: String, inputs: List<String>, output: String, vararg attributes: Pair<String, Long>) = apply {
        graph.of(1) {
            inputs.forEach { text(1, it) }
            text(2, output); text(4, op)
            attributes.forEach { (name, value) -> of(5) { text(1, name); int(3, value); int(20, 2) } }
        }
    }
    fun floats(name: String, values: FloatArray, vararg dims: Long) = apply {
        val raw = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN).apply { values.forEach(::putFloat) }.array()
        graph.of(5) { dims.forEach { int(1, it) }; int(2, FLOAT); text(8, name); bytes(9, raw) }
    }
    fun longs(name: String, vararg values: Long) = apply {
        val raw = ByteBuffer.allocate(values.size * 8).order(ByteOrder.LITTLE_ENDIAN).apply { values.forEach(::putLong) }.array()
        graph.of(5) { int(1, values.size.toLong()); int(2, INT64); text(8, name); bytes(9, raw) }
    }
    fun bytes(): ByteArray = Proto().apply {
        int(1, 8)
        bytes(7, Proto().apply { out.write(graph.out.toByteArray()); text(2, "tiny") }.out.toByteArray())
        of(8) { text(1, ""); int(2, opset) }
    }.out.toByteArray()

    companion object {
        const val FLOAT = 1L
        const val INT64 = 7L

        /** The words the tiny models know; each is followed by the next, and `end` stops */
        val WORDS = listOf("unk", "start", "one", "two", "three", "four", "end")
        val END = WORDS.indexOf("end").toLong()

        fun tokenizer(): String = """{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{${WORDS.withIndex().joinToString(",") { (i, w) -> "\"$w\":$i" }}},"unk_token":"unk"}}"""

        /** [V, V]: after word i, i + 1 is by far the likeliest */
        private val next: FloatArray get() = FloatArray(WORDS.size * WORDS.size) { if (it % WORDS.size == it / WORDS.size + 1) 20f else 0f }
        private val v = WORDS.size.toLong()

        /** A decoder that says the next word, with a cache of what it read when [cache] */
        fun decoder(cache: Boolean = true, positions: Boolean = true): ByteArray = TinyOnnx().apply {
            input("input_ids", INT64, "batch", "seq")
            input("attention_mask", INT64, "batch", "total")
            if (positions) input("position_ids", INT64, "batch", "seq")
            floats("next", next, v, v)
            node("Gather", listOf("next", "input_ids"), "logits")
            output("logits", FLOAT, "batch", "seq", v)
            if (cache) {
                input("past_key_values.0.key", FLOAT, "batch", 1, "past", 1)
                longs("axes", 1, 3)
                node("Cast", listOf("input_ids"), "read", "to" to FLOAT)
                node("Unsqueeze", listOf("read", "axes"), "wide")
                node("Concat", listOf("past_key_values.0.key", "wide"), "present.0.key", "axis" to 2L)
                output("present.0.key", FLOAT, "batch", 1, "total", 1)
            }
        }.bytes()

        /** [width] numbers a word, and the third input a BERT takes when [types] */
        fun encoder(width: Int = 2, types: Boolean = false): ByteArray = TinyOnnx().apply {
            if (types) input("token_type_ids", INT64, "batch", "seq")
            input("input_ids", INT64, "batch", "seq")
            input("attention_mask", INT64, "batch", "seq")
            floats("words", FloatArray(WORDS.size * width) { if (width > 2) (if (it % width == (it / width) % width) 1f else 0f) else it.toFloat() }, v, width.toLong())
            node("Gather", listOf("words", "input_ids"), "last_hidden_state")
            output("last_hidden_state", FLOAT, "batch", "seq", width)
        }.bytes()

        /** The decoder of a pair: it takes what the encoder gave, and says the next word whatever that was */
        fun crossDecoder(): ByteArray = TinyOnnx().apply {
            input("input_ids", INT64, "batch", "seq")
            input("encoder_hidden_states", FLOAT, "batch", "enc", 2)
            input("encoder_attention_mask", INT64, "batch", "enc")
            floats("next", next, v, v)
            node("Gather", listOf("next", "input_ids"), "logits")
            output("logits", FLOAT, "batch", "seq", v)
        }.bytes()

        fun File.put(name: String, content: Any): File = File(this, name).apply { parentFile.mkdirs(); if (content is ByteArray) writeBytes(content) else writeText(content.toString()) }
    }
}
