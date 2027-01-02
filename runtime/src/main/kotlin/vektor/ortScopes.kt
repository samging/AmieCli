package vektor

import org.example.project.components.terminal.window.controller.modules.OrtJob
import org.example.project.components.terminal.window.controller.modules.OrtJobs
import org.example.project.components.terminal.window.controller.modules.OrtLater
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import org.vektor.api.VInterp
import org.example.project.components.terminal.window.controller.modules.OrtScopes as KeptScopes

/**
 * The blocks that decide how long what they open stays open, and what they keep, for a program without a block of
 * [withInterpreter]. Each is imported by its name and called bare:
 *
 * ```kotlin
 * import vektor.initModel
 * import vektor.ortScopes
 * import vektor.ortScopes.ortStatic
 *
 * val model by ortStatic("sentiment") { initModel("sst2") }
 * ortScopes.print().forEach(::println)
 * ortScopes.freeAll()
 * ```
 *
 * In Java `import static vektor.ortScopes.ortStatic`. An object and no interface, since Kotlin imports a function from an object
 * only. A text or a list taken by delegation, `val label by ortClosable("once") { … }`, needs `import vektor.ortScopes.getValue`
 * here; a script and a block of [withInterpreter] have it. They are the calls a script has ([ScriptLogger]), which say more of each
 */
@Suppress("ClassName")
object ortScopes : ByValue {
    // The AMP folder is settled and the process answers `vektor session list` from the first call on, as from initModel's
    private val script: ScriptLogger get() = VInterp.script()

    /** What the block opens is closed when it ends, however it ends. Returns the block's value */
    @JvmStatic
    @JvmOverloads
    fun <T> ortClosable(name: String = "closable", block: () -> T): T = script.ortClosable(name, block)

    /** `val label by ortClosable("one").lazy { … }`: the block runs at the first use of label */
    @JvmStatic
    @JvmOverloads
    fun ortClosable(name: String = "closable"): OrtLater = script.ortClosable(name)

    /** What the block opens stays open until [free], [freeAll] or terminate. Returns the block's value */
    @JvmStatic
    @JvmOverloads
    fun <T> ortStatic(name: String = "static", block: () -> T): T = script.ortStatic(name, block)

    /** [ortStatic] of a block that gives a model: the name's type is what lets the compiler tell the two apart by what the block gives */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortStatic(name: CharSequence, block: () -> M): M = script.ortStatic(name, block)

    /** `val model by ortStatic("sentiment").lazy { … }`: nothing opens until the first use of model */
    @JvmStatic
    @JvmOverloads
    fun ortStatic(name: String = "static"): OrtLater = script.ortStatic(name)

    /** Kept while an open model outside the required scopes needs what the block opened. Returns the block's value */
    @JvmStatic
    @JvmOverloads
    fun <T> ortRequired(name: String = "required", block: () -> T): T = script.ortRequired(name, block)

    /** [ortRequired] of a block that gives a model */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortRequired(name: CharSequence, block: () -> M): M = script.ortRequired(name, block)

    /** `val model by ortRequired("shared").lazy { … }`: the block runs at the first use of model */
    @JvmStatic
    @JvmOverloads
    fun ortRequired(name: String = "required"): OrtLater = script.ortRequired(name)

    /** Kept like [ortStatic], at most [max] sessions under the name: one more closes the oldest. Returns the block's value */
    @JvmStatic
    fun <T> ortLimited(name: String, max: Int, block: () -> T): T = script.ortLimited(name, max, block)

    /** [ortLimited] of a block that gives a model */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortLimited(name: CharSequence, max: Int, block: () -> M): M = script.ortLimited(name, max, block)

    /** `val model by ortLimited("three", 3).lazy { … }`: the block runs at the first use of model */
    @JvmStatic
    fun ortLimited(name: String, max: Int): OrtLater = script.ortLimited(name, max)

    /** Kept like [ortStatic] while it all takes [max] of memory at most, "4 GB" or "512 MB": over that, the one asked for longest ago is closed. Returns the block's value */
    @JvmStatic
    fun <T> ortBounded(name: String, max: String, block: () -> T): T = script.ortBounded(name, max, block)

    /** [ortBounded] of a block that gives a model */
    @JvmSynthetic
    @OptIn(kotlin.experimental.ExperimentalTypeInference::class)
    @OverloadResolutionByLambdaReturnType
    fun <M : InteractionModel> ortBounded(name: CharSequence, max: String, block: () -> M): M = script.ortBounded(name, max, block)

    /** `val model by ortBounded("models", "4 GB").lazy { … }`: the block runs at the first use of model */
    @JvmStatic
    fun ortBounded(name: String, max: String): OrtLater = script.ortBounded(name, max)

    /** [ortClosable] on a thread of its own: the call returns a job at once, and its value, by delegation or `await()`, waits for it */
    @JvmStatic
    @JvmOverloads
    fun <T> ortAsync(name: String = OrtJobs.DEFAULT_NAME, block: () -> T): OrtJob<T> = script.ortAsync(name, block)

    /** One line per kept scope that holds something */
    @JvmStatic
    fun print(): List<String> = KeptScopes.print()

    /** Closes what the kept scope [name] holds, the last opened first; how many were closed */
    @JvmStatic
    fun free(name: String): Int = KeptScopes.free(name)

    /** Closes what every kept scope holds, the last opened first; how many were closed */
    @JvmStatic
    fun freeAll(): Int = KeptScopes.freeAll()
}
