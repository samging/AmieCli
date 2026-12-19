package org.example.project.components.terminal.window.controller.export

import modelrt.convert.PteBackend
import org.example.project.components.terminal.conversion.ModelConversions
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The ExecuTorch `.pte` of an ExportedProgram, for a bundle exported with `--pte`: AmieConversion's pt2Topte, called as
 * a module through modelrt (cached by content), with the weights inside the `.pte`, so the bundle carries one file.
 * The program is checked before it is copied: it must answer as the ExportedProgram does in PyTorch.
 */
internal object PteExport {
    class Result(val exit: Int, val log: String)

    fun convert(program: File, into: File): Result {
        val pipeline = ModelConversions.pipeline
        val files = pipeline.pteFromProgram(program.toPath(), PteBackend.XNNPACK, externalWeights = false)
        val check = pipeline.loadPte(files).use { pipeline.verify(program.toPath(), it) }
        check(check.passed) { "the .pte of ${program.name} doesn't answer as its ExportedProgram does: ${check.reason}" }
        into.parentFile?.mkdirs()
        Files.copy(files.pte, into.toPath(), StandardCopyOption.REPLACE_EXISTING)
        return Result(0, check.steps.joinToString("\n"))
    }
}
