package org.example.project.components.terminal.window.controller.modules

/**
 * An ort block without its block yet, what `ortStatic("sentiment")` alone gives: `val model by ortStatic("sentiment").lazy { initModel("sst2") }`
 */
class OrtLater internal constructor(private val scope: Scope) {
    internal interface Scope {
        fun <T> run(block: () -> T): T
    }

    /**
     * The value of [block], which runs at the first use, once, inside this ort block, on the thread that uses it: nothing
     * opens for a value that is never used. A block that throws runs again at the next use
     */
    fun <T> lazy(block: () -> T): Lazy<T> = kotlin.lazy { scope.run(block) }
}
