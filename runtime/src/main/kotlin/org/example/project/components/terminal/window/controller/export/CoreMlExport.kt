package org.example.project.components.terminal.window.controller.export

import org.example.project.util.deleteTree
import org.example.project.components.terminal.conversion.ModelConversions
import java.io.File

/**
 * The CoreML model of an ExportedProgram, for a bundle exported for macOS: AmieConversion's pt2ToMlmodel, called as a
 * module through modelrt (cached by content), checked before it is copied into the bundle: it must answer as the
 * ExportedProgram does in PyTorch, within CoreML's float16.
 */
internal object CoreMlExport {
    fun convert(pt2: File, into: File) {
        val pipeline = ModelConversions.pipeline
        val mlpackage = pipeline.mlpackageFromProgram(pt2.toPath())
        val check = pipeline.loadCoreML(mlpackage).use { pipeline.verify(pt2.toPath(), it) }
        check(check.passed) { "the CoreML model of ${pt2.name} doesn't answer as its ExportedProgram does: ${check.reason}" }
        into.parentFile?.mkdirs()
        into.deleteTree()
        mlpackage.toFile().copyRecursively(into, overwrite = true)
    }
}
