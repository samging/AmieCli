package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random

/** Rows about lights, the weather and greetings, and an encoder of twelve numbers that tells them apart by their words */
internal object Topics : Embedder {
    const val DIM = 12
    val LABELS = listOf("greeting", "lights", "weather")
    private val words = listOf(
        listOf("hello", "hi", "morning"), listOf("lamp", "light", "bright"), listOf("rain", "sun", "cold"), listOf("song", "music", "play"),
    )
    /** How many texts were asked for, over every call */
    val embedded = AtomicInteger()

    override fun embed(texts: List<String>, onProgress: (Int, Int) -> Unit): List<FloatArray> = texts.mapIndexed { i, text ->
        embedded.incrementAndGet()
        onProgress(i + 1, texts.size)
        vector(text)
    }

    fun vector(text: String): FloatArray {
        val random = Random(text.lowercase().hashCode())
        val v = FloatArray(DIM) { random.nextFloat() * 0.1f }
        words.forEachIndexed { topic, ws -> ws.forEach { if (it in text.lowercase()) v[topic] += 1f } }
        return v
    }

    private val tails = listOf("in the hall", "for me please", "right now", "over there", "again today", "near the door", "if you can", "at home", "one more time", "before we go")

    /** [perLabel] different rows of every label */
    fun rows(perLabel: Int = 10): List<LabeledText> = LABELS.flatMapIndexed { topic, label ->
        (0 until perLabel).map { i -> LabeledText("${words[topic][i % 3]} ${tails[i % tails.size]}${if (i >= tails.size) " $i" else ""}", label) }
    }

    /** Rows of a label the first build doesn't know */
    fun music(n: Int = 8): List<LabeledText> = (0 until n).map { LabeledText("${words[3][it % 3]} ${tails[it]}", "music") }
}
