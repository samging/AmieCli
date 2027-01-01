package org.example.project.components.terminal.initModel

import vektor.InteractionModel

/**
 * One kind of model initModel opens by name: [opens] says whether a name is its own (null is a bare initModel(), the
 * default model), [open] opens it. initModel knows no model itself; each kind comes in as one of these, so it depends on
 * no encoder, tokenizer or BERT code (the app's kinds are BertOpeners').
 */
interface ModelOpener {
    /** What it opens, as a refusal names it: "the bundled NER model", "a model modelBuilder exported" */
    val kind: String

    /** Whether [name] is one of its models; null is initModel() with no name */
    fun opens(name: String?): Boolean

    /** Opens [name], which [opens] took; what it lacks is refused with everything missing in the message */
    fun open(name: String?): InteractionModel
}

/**
 * initModel by name: the first of [openers] that opens [moduleName] opens it, and no name is the default model. A model
 * of a format initModel does not run yet is warned of and stopped at its TODO, see [ModelSupport].
 */
class InitModel(private val moduleName: String? = null, private val openers: List<ModelOpener>) {

    fun create(): InteractionModel {
        val opener = openers.firstOrNull { it.opens(moduleName) } ?: throw IllegalArgumentException(
            (if (moduleName == null) "initModel(): there is no default model" else "initModel(\"$moduleName\"): nothing opens it") +
                "; initModel opens ${openers.joinToString { it.kind }.ifEmpty { "no kind of model here" }}"
        )
        return opener.open(moduleName)
    }
}
