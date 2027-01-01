package vektor

import kotlin.reflect.KProperty

/**
 * `val label by ortClosable("once") { initModel("sst2").predict(text) }`: what a block gives, taken by delegation. A model has its
 * own ([InteractionModel.getValue]), and these are for the answers of one: a text, a list, a number, a yes or no, an array.
 * One for any type would take the value of a `by lazy` for itself, and one for a map Kotlin's own `by map`; a value of
 * another type goes by `.lazy { }`. A script has the same ones in its header ([HEADER])
 */
interface ByValue {
    @JvmSynthetic operator fun <T : String?> T.getValue(owner: Any?, property: KProperty<*>): T = this
    @JvmSynthetic operator fun <T : List<*>?> T.getValue(owner: Any?, property: KProperty<*>): T = this
    @JvmSynthetic operator fun <T : Number?> T.getValue(owner: Any?, property: KProperty<*>): T = this
    @JvmSynthetic operator fun <T : Boolean?> T.getValue(owner: Any?, property: KProperty<*>): T = this
    @JvmSynthetic operator fun FloatArray.getValue(owner: Any?, property: KProperty<*>): FloatArray = this
    @JvmSynthetic operator fun LongArray.getValue(owner: Any?, property: KProperty<*>): LongArray = this

    companion object {
        /** The functions above, as a script's header declares them, and a model's: a script doesn't see the one it has itself through a block */
        internal val HEADER: List<String> =
            listOf("@Suppress(\"EXTENSION_SHADOWED_BY_MEMBER\") " + declared("<T : vektor.InteractionModel?> T", "T")) +
                listOf("String?", "List<*>?", "Number?", "Boolean?").map { declared("<T : $it> T", "T") } + listOf("FloatArray", "LongArray").map { declared(it, it) }

        private fun declared(receiver: String, type: String) = "operator fun $receiver.getValue(owner: Any?, property: kotlin.reflect.KProperty<*>): $type = this"
    }
}
