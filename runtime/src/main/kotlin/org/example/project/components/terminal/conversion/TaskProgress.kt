package org.example.project.components.terminal.conversion

import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * The steps of a long task as it goes (a conversion, a big model opening), each a line of the console as every other
 * one, so nothing is drawn over what a script prints. A step is said when it starts; the converters and ONNX Runtime's
 * load say nothing finer than their steps, so one that takes long is said again with its time, every [AGAIN_SECONDS]
 */
object TaskProgress {
    /** [block] said as [task] going through [steps]; it calls the function it is given as each step begins */
    fun <T> track(task: String, steps: List<String>, againEvery: Long = AGAIN_SECONDS * 1000, block: (step: (Int) -> Unit) -> T): T {
        val began = System.nanoTime()
        val now = AtomicReference("")
        val again = clock.scheduleAtFixedRate({ if (now.get().isNotEmpty()) say("$task: ${now.get()}, ${time(began)} so far") }, againEvery, againEvery, TimeUnit.MILLISECONDS)
        return try {
            block { i ->
                now.set((if (steps.size > 1) "${i + 1}/${steps.size} " else "") + steps[i])
                say("$task: ${now.get()}")
            }.also { say("$task: done in ${time(began)}") }
        } finally {
            again.cancel(false)
        }
    }

    private const val AGAIN_SECONDS = 30L
    private val clock by lazy { Executors.newSingleThreadScheduledExecutor { Thread(it, "vektor-progress").apply { isDaemon = true } } }

    private fun say(line: String) = logInternal(line, LogLevel.INFO)

    private fun time(since: Long): String = ((System.nanoTime() - since) / 1e9).let { s ->
        if (s < 60) "%.1f s".format(Locale.US, s) else "%d min %d s".format(s.toInt() / 60, s.toInt() % 60)
    }
}
