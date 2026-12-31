package org.example.project.components.terminal.initModel

import java.io.File

/** ModelFixtures for the Java tests, which can't reach an internal object */
object JavaFixtures {
    /** A model of four numbers in and three labels out, in AMP/models as [name] */
    @JvmStatic
    fun model(name: String): File = ModelFixtures.importedFolder(name, mapOf("model.onnx" to ModelFixtures.denseOnnx()))

    @JvmStatic
    val labels: List<String> get() = ModelFixtures.LABELS
}
