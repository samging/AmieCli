package org.example.project.components.terminal.window.controller.modelLoaders

/**
 * What ONNX models run on: the CPU, or the [gpu] through ONNX Runtime's WebGPU (Metal on a Mac, Vulkan on Linux,
 * Direct3D on Windows), and how many [threads] a model gets on the CPU, null for one per core (ExecuTorch: for the fast cores). It is chosen for a block
 * (`withInterpreter("--gpu") { }`) or for the whole process (`vektor --gpu`), and counts for the models opened there: one
 * open already stays where it is.
 *
 * As the block of OrtScopes, the choice belongs to the thread, and an ortAsync block or a template carries it to its
 * own. The heads modelBuilder trains and their shared encoder stay on the CPU. On ExecuTorch (initModelOptimized) the text
 * models go to the GPU where there is MLX for it, on a Mac with Apple silicon, and say so where there isn't
 */
data class Engine(val gpu: Boolean = false, val threads: Int? = null) {
    init {
        require(threads == null || threads > 0) { "--threads takes a number from 1, not $threads" }
    }

    companion object {
        /** The process's, where no block chose: set once by the command line */
        @Volatile var default = Engine()

        private val chosen = ThreadLocal<Engine?>()

        internal val current: Engine get() = chosen.get() ?: default

        /** Runs [block] with [engine] in force on this thread, and puts back the one before */
        internal fun <T> with(engine: Engine, block: () -> T): T {
            val before = chosen.get()
            chosen.set(engine)
            try {
                return block()
            } finally {
                if (before == null) chosen.remove() else chosen.set(before)
            }
        }
    }
}
