package org.example.project.components.terminal.window.controller.runtime

import java.io.File
import java.util.Base64
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.longOrNull
import vektor.InteractionModel
import vektor.Prediction
import ai.onnxruntime.OnnxTensor
import vektor.TensorSpec
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import vektor.typeName
import vektor.tensorOf
import vektor.shape
import vektor.reading
import vektor.floats
import vektor.array
import org.example.project.components.terminal.window.controller.modelLoaders.OrtFeeds

/** What a model behind an adapter can be given */
enum class Takes(val word: String) { TEXT("text"), IMAGE("image"), AUDIO("audio"), TENSORS("inputs") }

/** A request that can't be answered as it was sent: [status] and the reason are the reply */
internal class BadRequest(val status: Int, message: String) : Exception(message)

/**
 * What an application sent, in none of the models' own encodings. It may hold a text, an image and tensors at once: the
 * model answering now gets what it takes of them, so the application goes on sending the same when the model changes.
 */
internal class AdapterRequest(val text: String? = null, val image: ByteArray? = null, val audio: ByteArray? = null, val tensors: JsonElement? = null) {
    val has: List<Takes> get() = listOfNotNull(Takes.TEXT.takeIf { text != null }, Takes.IMAGE.takeIf { image != null }, Takes.AUDIO.takeIf { audio != null }, Takes.TENSORS.takeIf { tensors != null })

    companion object {
        private val NAMES = mapOf(
            Takes.TEXT to listOf("text", "prompt", "query", "question", "sentence", "message"),
            Takes.IMAGE to listOf("image", "photo", "picture"),
            Takes.AUDIO to listOf("audio", "sound"),
            Takes.TENSORS to listOf("inputs", "tensors", "numbers"),
        )

        /**
         * The body of a request: JSON, an image or a sound as it is, or plain text. [fields] are the application's own
         * names for what Vektor calls text, image, audio and inputs: `{"review": "text"}`
         */
        fun parse(contentType: String?, body: ByteArray, fields: Map<String, String> = emptyMap()): AdapterRequest {
            if (body.isEmpty()) throw BadRequest(400, "the request is empty; send {\"text\": \"...\"}, {\"image\": \"<base64>\"}, {\"inputs\": {...}} or a file's bytes")
            val type = contentType.orEmpty().substringBefore(';').trim().lowercase()
            // By what the bytes are: a client's word for them is often only its default
            if (isImage(body)) return AdapterRequest(image = body)
            if (isSound(body)) return AdapterRequest(audio = body)
            if (type.startsWith("image/") || type.startsWith("audio/")) throw BadRequest(415, "that is no ${type.substringBefore('/')} Vektor reads (png, jpeg, gif, bmp; wav, aiff, au)")
            val sent = try {
                Charsets.UTF_8.newDecoder().decode(java.nio.ByteBuffer.wrap(body)).toString()
            } catch (e: java.nio.charset.CharacterCodingException) {
                throw BadRequest(415, "the request is neither text, JSON, an image nor a sound")
            }
            val json = if (type == "text/plain") null else runCatching { Json.parseToJsonElement(sent) }.getOrElse {
                if (type.endsWith("json")) throw BadRequest(400, "the request says it is JSON and isn't") else null
            }
            return when {
                json is JsonObject -> of(json, fields)
                json is JsonArray -> AdapterRequest(tensors = json)
                json is JsonPrimitive && json.isString -> AdapterRequest(text = json.content)
                else -> AdapterRequest(text = sent)
            }
        }

        private fun of(json: JsonObject, fields: Map<String, String>): AdapterRequest {
            fun find(kind: Takes): JsonElement? =
                (fields.filterValues { it == kind.word }.keys + NAMES.getValue(kind)).firstNotNullOfOrNull { json[it]?.takeIf { v -> v !is JsonNull } }
            fun string(kind: Takes): String? = find(kind)?.let { (it as? JsonPrimitive)?.takeIf(JsonPrimitive::isString)?.content ?: throw BadRequest(400, "${kind.word} is a string") }
            val request = AdapterRequest(
                string(Takes.TEXT),
                string(Takes.IMAGE)?.let { bytes(it, "image") }?.also { if (!isImage(it)) throw BadRequest(415, "image holds no png, jpeg, gif or bmp") },
                string(Takes.AUDIO)?.let { bytes(it, "audio") }?.also { if (!isSound(it)) throw BadRequest(415, "audio holds no wav, aiff or au") },
                find(Takes.TENSORS),
            )
            if (request.has.isEmpty()) throw BadRequest(400, "nothing to ask a model in {${json.keys.joinToString()}}; the names are text, image, audio and inputs")
            return request
        }

        // Never a path: a request must not make this machine read its own files
        private fun bytes(value: String, what: String): ByteArray = try {
            Base64.getDecoder().decode(value.substringAfter(";base64,").filterNot(Char::isWhitespace))
        } catch (e: IllegalArgumentException) {
            throw BadRequest(400, "$what is the file's bytes in base64, or a data: URL")
        }

        private fun ByteArray.starts(vararg with: Int, at: Int = 0): Boolean = size >= at + with.size && with.indices.all { this[at + it] == with[it].toByte() }
        private fun ByteArray.says(word: String, at: Int = 0): Boolean = starts(*word.map { it.code }.toIntArray(), at = at)

        fun isImage(b: ByteArray): Boolean = b.starts(0xff, 0xd8, 0xff) || b.starts(0x89, 0x50, 0x4e, 0x47) || b.says("GIF8") || (b.says("BM") && b.starts(0, 0, 0, 0, at = 6))
        fun isSound(b: ByteArray): Boolean = (b.says("RIFF") && b.says("WAVE", 8)) || (b.says("FORM") && b.says("AIF", 8)) || b.says(".snd")
    }
}

/** A model's answer in the one form every model's takes: [answer] is always there when there is one thing to say */
internal class AdapterReply(val answer: String?, val predictions: List<Prediction> = emptyList(), val outputs: Map<String, OnnxTensor> = emptyMap(), val audio: ByteArray? = null)

/** Between an application's request and a model: which of what was sent the model takes, in its own encoding, and its answer back */
internal object ModelAdapter {
    /** What [model] takes, what suits it best first */
    fun takes(model: InteractionModel): List<Takes> {
        val inputs = runCatching { model.inputs }.getOrDefault(emptyList())
        val tensors = listOfNotNull(Takes.TENSORS.takeIf { inputs.isNotEmpty() })
        return when {
            model.can("hear") || model.can("audio") -> listOf(Takes.AUDIO)
            model.can("image") -> listOf(Takes.IMAGE) + tensors
            inputs.isEmpty() || listOf("chat", "generate", "classify", "tag", "speak").any(model::can) || ModelText.takesText(inputs.map { it.name }) -> listOf(Takes.TEXT) + tensors
            else -> tensors
        }
    }

    fun ask(name: String, model: InteractionModel, request: AdapterRequest): AdapterReply {
        val takes = takes(model)
        val given = takes.firstOrNull { it in request.has }
            ?: throw BadRequest(422, "$name takes ${takes.joinToString(" or ") { it.word }}; the request has ${request.has.joinToString(" and ") { it.word }}")
        return try {
            when (given) {
                Takes.TEXT -> text(model, request.text!!)
                Takes.IMAGE -> file(request.image!!, "image") { photo ->
                    if (paired(model)) AdapterReply(written(model) { model.encode(photo) })
                    else (model.see(photo) ?: throw BadRequest(422, "$name takes no photo")).let { seen ->
                        val scores = scores(seen.answer)
                        if (scores != null) AdapterReply(scores.first().label, scores) else AdapterReply(null, outputs = seen.outputs)
                    }
                }
                Takes.AUDIO -> file(request.audio!!, "wav") { sound -> AdapterReply(if (paired(model)) written(model) { model.encode(sound) } else model.inference(sound.path).joinToString("\n").trim()) }
                Takes.TENSORS -> AdapterReply(null, outputs = feeds(request.tensors!!, model.inputs).let { fed -> try { model.run(fed) } finally { fed.values.forEach { it.close() } } })
            }
        } catch (e: IllegalArgumentException) {
            throw BadRequest(422, e.message ?: "$name can't take that")
        } catch (e: UnsupportedOperationException) {
            throw BadRequest(422, e.message ?: "$name can't take that")
        }
    }

    private fun paired(model: InteractionModel) = model.can("encoder") && model.can("decoder")

    private fun text(model: InteractionModel, text: String): AdapterReply {
        if (text.isBlank()) throw BadRequest(400, "the text is empty")
        if (paired(model)) return AdapterReply(written(model) { model.encode(text) })
        val lines = model.inference(text)
        if (model.can("speak")) {
            val spoken = lines.firstOrNull()?.let(::File)?.takeIf { it.isFile } ?: throw IllegalStateException("the voice wrote no sound")
            return AdapterReply(null, audio = spoken.readBytes())
        }
        val scores = if (model.can("generate") || model.can("chat")) null else scores(lines)
        return if (scores != null) AdapterReply(scores.first().label, scores) else AdapterReply(lines.joinToString("\n"))
    }

    /** `label:score` lines as predictions; null when any of them is something else */
    private fun scores(lines: List<String>): List<Prediction>? = lines.map(Prediction::parse).takeIf { all -> all.isNotEmpty() && all.all { it.score != null } }

    /** The words of an encoder and decoder pair: the likeliest token a step, until the one that ends it */
    private fun written(model: InteractionModel, encode: () -> vektor.Encoded): String {
        encode().use { encoded -> return written(model, encoded) }
    }

    private fun written(model: InteractionModel, encoded: vektor.Encoded): String {
        val start = model.startTokens(encoded).takeIf { it.isNotEmpty() } ?: throw IllegalStateException("its config names no token the decoder starts from")
        val ids = start.toMutableList()
        while (ids.size < start.size + MOST_TOKENS) {
            val row = model.decoder.run(model.decoderFeeds(encoded, ids.toLongArray())).reading { out ->
                val logits = out["logits"] ?: out.values.first()
                logits.floats().let { all -> all.copyOfRange(all.size - logits.shape.last().toInt(), all.size) }
            }
            val next = row.indices.maxBy { row[it] }.toLong()
            if (next == model.endToken) break
            ids += next
        }
        return model.text(ids.drop(start.size).toLongArray()).trim()
    }

    private fun <T> file(bytes: ByteArray, kind: String, block: (File) -> T): T {
        val file = kotlin.io.path.createTempFile("vektor-adapter", ".$kind").toFile()
        try {
            file.writeBytes(bytes)
            return block(file)
        } finally {
            file.delete()
        }
    }

    /** `{"name": values}` for [specs]; values alone are the one input a model has */
    fun feeds(sent: JsonElement, specs: List<TensorSpec>): Map<String, OnnxTensor> {
        val named = (sent as? JsonObject)?.takeUnless { "data" in it }
        if (named == null) {
            val only = specs.singleOrNull() ?: throw IllegalArgumentException("the model has ${specs.size} inputs, each needs its name: ${specs.joinToString()}")
            return mapOf(only.name to tensor(sent, only))
        }
        val unknown = named.keys - specs.map { it.name }.toSet()
        // One input under another model's name for it is still that input
        if (specs.size == 1 && named.size == 1) return mapOf(specs[0].name to tensor(named.values.single(), specs[0]))
        require(unknown.isEmpty() && specs.all { it.name in named }) { "the model takes ${specs.joinToString()}; the request gives ${named.keys.joinToString()}" }
        return specs.associate { it.name to tensor(named.getValue(it.name), it) }
    }

    /** Nested lists of numbers, a flat list in the shape [spec] declares, or `{"shape", "data"}` */
    fun tensor(sent: JsonElement, spec: TensorSpec): OnnxTensor {
        val flat = ArrayList<JsonPrimitive>()
        fun shapeOf(e: JsonElement, depth: Int = 0): List<Long> = when (e) {
            is JsonArray -> {
                require(depth < MOST_DIMENSIONS) { "${spec.name}: lists nested over $MOST_DIMENSIONS deep" }
                val inner = e.map { shapeOf(it, depth + 1) }
                require(inner.distinct().size <= 1) { "${spec.name}: the lists are not all of one length" }
                listOf(e.size.toLong()) + (inner.firstOrNull() ?: emptyList())
            }
            is JsonPrimitive -> emptyList<Long>().also { flat += e }
            is JsonObject -> throw IllegalArgumentException("${spec.name}: numbers, not an object")
        }
        val body = (sent as? JsonObject)?.let { it["data"] ?: throw IllegalArgumentException("${spec.name}: {\"shape\": [...], \"data\": [...]}") } ?: sent
        val nested = shapeOf(body)
        val said = ((sent as? JsonObject)?.get("shape") as? JsonArray)?.map { (it as? JsonPrimitive)?.longOrNull?.takeIf { n -> n > 0 } ?: throw IllegalArgumentException("${spec.name}: a shape is whole numbers over 0") }
        val rank = spec.shape?.size
        val shape = when {
            said != null -> said
            nested.size == rank -> nested
            // One of a batch
            rank != null && nested.size > 1 && nested.size == rank - 1 -> listOf(1L) + nested
            else -> OrtFeeds.shapeFor(spec.shape, flat.size, spec.name)
        }
        require(shape.fold(1L) { a, b -> Math.multiplyExact(a, b) } == flat.size.toLong()) { "${spec.name}: ${flat.size} numbers don't fill $shape" }
        fun bad(p: JsonPrimitive): Nothing = throw IllegalArgumentException("${spec.name}: ${p.content.take(20)} is no ${spec.type ?: "number"}")
        val whole = spec.type in setOf("int64", "int32", "bool", "int8", "uint8", "int16")
        val dims = shape.toLongArray()
        return if (whole) tensorOf(LongArray(flat.size) { i -> flat[i].let { it.longOrNull ?: it.booleanOrNull?.let { b -> if (b) 1L else 0L } ?: bad(it) } }, *dims)
        else tensorOf(FloatArray(flat.size) { i -> flat[i].takeUnless { it.isString }?.doubleOrNull?.toFloat() ?: bad(flat[i]) }, *dims)
    }

    /** A tensor in a reply; the numbers of one too large to be read as text are left out, and that is said */
    fun json(tensor: OnnxTensor): JsonObject = buildJsonObject {
        put("type", JsonPrimitive(tensor.typeName))
        put("shape", JsonArray(tensor.shape.map { JsonPrimitive(it) }))
        val count = tensor.shape.fold(1L) { a, b -> a * b }
        if (count > MOST_NUMBERS) put("omitted", JsonPrimitive("$count numbers, over $MOST_NUMBERS"))
        else put("data", JsonArray(when (val d = tensor.array()) {
            is FloatArray -> d.map { if (it.isFinite()) JsonPrimitive(it) else JsonNull }
            is DoubleArray -> d.map { if (it.isFinite()) JsonPrimitive(it) else JsonNull }
            is LongArray -> d.map { JsonPrimitive(it) }
            is IntArray -> d.map { JsonPrimitive(it) }
            is ByteArray -> d.map { JsonPrimitive(it) }
            is BooleanArray -> d.map { JsonPrimitive(it) }
            is Array<*> -> d.map { JsonPrimitive(it.toString()) }
            else -> listOf(JsonPrimitive(d.toString()))
        }))
    }

    private const val MOST_TOKENS = 128
    private const val MOST_DIMENSIONS = 32
    private const val MOST_NUMBERS = 1_000_000L
}
