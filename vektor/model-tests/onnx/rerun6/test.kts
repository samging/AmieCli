import java.io.File
val argv = System.getProperty("vektor.args").orEmpty().split("\n")
val name = argv[0]; val group = argv[1]; val task = argv[2]; val work = File(argv[3])
val t0 = System.nanoTime()
fun out(stage: String, ok: Boolean, what: String) =
    println("RESULT\t${if (ok) "OK" else "FAIL"}\t$stage\t%.1f\t%s".format((System.nanoTime() - t0) / 1e9, what.replace(Regex("\\s+"), " ").take(300)))

// A tone for speech recognition, a white image for image to text
fun tone(): File = File(work, "tone.wav").also { f ->
    if (f.isFile) return@also
    val n = 16_000; val pcm = java.nio.ByteBuffer.allocate(n * 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
    for (i in 0 until n) pcm.putShort((8000 * Math.sin(2 * Math.PI * 440 * i / 16_000.0)).toInt().toShort())
    val h = java.nio.ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN).apply {
        put("RIFF".toByteArray()); putInt(36 + n * 2); put("WAVE".toByteArray()); put("fmt ".toByteArray()); putInt(16); putShort(1); putShort(1)
        putInt(16_000); putInt(32_000); putShort(2); putShort(16); put("data".toByteArray()); putInt(n * 2) }
    f.writeBytes(h.array() + pcm.array())
}
fun white(): File = File(work, "white.png").also { f ->
    val img = java.awt.image.BufferedImage(384, 384, java.awt.image.BufferedImage.TYPE_INT_RGB)
    img.createGraphics().apply { color = java.awt.Color.WHITE; fillRect(0, 0, 384, 384); dispose() }
    javax.imageio.ImageIO.write(img, "png", f)
}

val m = try { initModel(name) } catch (e: Throwable) { out("check", false, e.message ?: e.javaClass.simpleName); null }
if (m != null) try {
    // What initModel opened decides the answer, not the task: a pair is wired as a script wires it, one session that
    // generates is asked a chat, any other one session a text of its kind, else its tensors are said
    val pair = m.can("encoder") && m.can("decoder")
    val text = when (task) {
        "summarization" -> "The city council met on Tuesday to discuss the new park. After a long debate, members voted to fund it, and work will start in spring."
        "translation" -> "The house is wonderful."
        else -> "I love this, it works great."
    }
    val answer = when {
        pair -> {
            val e = when (task) {
                "automatic-speech-recognition" -> m.encode(tone())
                "image-to-text" -> m.encode(white())
                else -> m.encode(text)
            }
            val starts = m.startTokens(e); val ids = starts.toMutableList()
            for (i in 1..20) {
                val logits = m.decoder.run(m.decoderFeeds(e, ids.toLongArray())).let { it["logits"] ?: it.values.first() }
                val vocab = logits.shape.last().toInt(); val last = logits.floats().takeLast(vocab)
                val best = last.indices.maxBy { last[it] }
                if (best.toLong() == m.endToken) break
                ids.add(best.toLong())
            }
            "decoded: " + m.text(ids.drop(starts.size).toLongArray())
        }
        m.can("generate") -> m.inference("""{"messages":[{"role":"user","content":"Name three colors."}],"temperature":0,"max_tokens":20}""").first()
        group == "tensor" || group == "speech" || group == "pair" -> try {
            if (group == "pair") "one session: " + m.inference(text).take(3).joinToString(" | ") else throw IllegalArgumentException()
        } catch (e: IllegalArgumentException) {
            "runs on tensors: " + m.inputs.joinToString { "${it.name} ${it.shape}" } + " -> " + m.outputs.joinToString { "${it.name} ${it.shape}" }
        }
        else -> m.inference(text).take(3).joinToString(" | ")
    }
    out("answer", true, answer)
} catch (e: Throwable) {
    out("answer", false, e.message ?: e.javaClass.simpleName)
} finally { runCatching { m?.close() } }
