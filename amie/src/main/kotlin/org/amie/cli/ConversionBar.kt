package org.amie.cli

import me.tongfei.progressbar.ProgressBar
import me.tongfei.progressbar.ProgressBarBuilder
import me.tongfei.progressbar.ProgressBarStyle
import org.example.project.components.terminal.conversion.TaskProgress
import java.time.Duration

/**
 * A conversion's steps as a progress bar (me.tongfei:progressbar) on stderr, with the time it has taken, at a terminal
 * only: a pipe or a script's output gets the lines a conversion says and no bar. The converters report whole steps,
 * so the bar moves a step at a time and its clock shows it is working in between
 */
internal object ConversionBar {
    fun install() {
        if (System.console() == null) return
        TaskProgress.listener = TaskProgress.Listener { task, steps ->
            val bar: ProgressBar = ProgressBarBuilder()
                .setTaskName(task)
                .setInitialMax(steps.size.toLong())
                .setStyle(ProgressBarStyle.COLORFUL_UNICODE_BLOCK)
                .setUpdateIntervalMillis(500)
                .setMaxRenderedLength(100)
                .hideEta()
                .clearDisplayOnFinish()
                .build()
            val started = System.nanoTime()
            object : TaskProgress.Shown {
                override fun step(index: Int, label: String) {
                    bar.stepTo(index.toLong())
                    bar.extraMessage = "${index + 1}/${steps.size} $label"
                }

                override fun close() {
                    bar.stepTo(steps.size.toLong())
                    bar.close()
                    System.err.println("$task: done in ${clock(Duration.ofNanos(System.nanoTime() - started))}")
                }
            }
        }
    }

    private fun clock(d: Duration): String = "%d:%02d".format(d.toMinutes(), d.toSecondsPart())
}
