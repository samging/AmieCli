package org.example.project.components.terminal.conversion

/**
 * The steps of a long task as it goes (a conversion, a big model opening), for whoever shows them: the CLI draws a
 * progress bar at a terminal, nothing listens elsewhere. A step is reported when it starts; the converters and ONNX
 * Runtime's load say nothing finer than their steps
 */
object TaskProgress {
    /** One conversion being shown; [step] moves it to step [index] of the steps it was started with */
    interface Shown : AutoCloseable {
        fun step(index: Int, label: String)
        override fun close()
    }

    fun interface Listener {
        /** A conversion of [task] began, to go through [steps] */
        fun started(task: String, steps: List<String>): Shown
    }

    @Volatile var listener: Listener? = null

    /** [block] reported as [task] through [steps]; it calls the function it is given as each step begins */
    fun <T> track(task: String, steps: List<String>, block: (step: (Int) -> Unit) -> T): T {
        val shown = listener?.let { runCatching { it.started(task, steps) }.getOrNull() } ?: return block {}
        return shown.use { s -> block { i -> runCatching { s.step(i, steps[i]) } } }
    }
}
