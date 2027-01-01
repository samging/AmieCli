package org.example.project.components.terminal.conversion

import modelrt.ModelKind
import modelrt.plan.Target
import java.io.File

/**
 * The files AmieConversion reads and writes, and who runs each:
 *
 * ```
 * model.onnx ──AOTI4onnx─┐               ┌─pt2Topte─────▶ model.pte + model.ptd   ExecuTorch: initModelOptimized
 * model.pt ────PyTorch───┼▶ program.pt2 ─┼─pt2ToMlmodel─▶ model.mlpackage         CoreML (macOS): initModel
 * model.gguf ──llm2pte───┘               └─AOTInductor──▶ compiled .pt2           AOTInductor (libtorch): initModel
 * ```
 * A GGUF is no [ModelFile]: [GgufPrograms] converts it.
 * initModelOptimized converts to a .pte and runs it; convertModel writes any of them; initModel runs what convertModel wrote that
 * is no .pte. A `.pte`, an `.mlpackage` and an AOTInductor `.pt2` are compiled: nothing converts out of them.
 */
enum class ModelFile(
    /** As the messages name it */
    val word: String,
    /** The extension of the file written */
    val extension: String,
    val label: String,
) {
    ONNX("onnx", "onnx", "ONNX"),
    /** torch.export's ExportedProgram: what every converter of AmieConversion shares */
    PROGRAM("pt2", "pt2", "an ExportedProgram (.pt2)"),
    /** What torch.jit.save wrote; initModel runs it as it is, and it converts to the others */
    TORCHSCRIPT("pt", "pt", "TorchScript (.pt)"),
    /** An ExecuTorch program; its weights in a `.ptd` beside it */
    PTE("pte", "pte", "ExecuTorch (.pte + .ptd)"),
    COREML("mlpackage", "mlpackage", "CoreML (.mlpackage)"),
    /** An AOTInductor package, compiled for libtorch */
    AOTI("aoti", "pt2", "an AOTInductor package (.pt2)");

    /** The kind modelrt knows it as */
    val kind: ModelKind get() = when (this) {
        ONNX -> ModelKind.ONNX
        PROGRAM -> ModelKind.PROGRAM
        TORCHSCRIPT -> ModelKind.TORCHSCRIPT
        PTE -> ModelKind.PTE
        COREML -> ModelKind.COREML
        AOTI -> ModelKind.AOTI
    }

    /** The target modelrt's plan has for it; null for ONNX and TorchScript, which nothing converts to */
    val target: Target? get() = when (this) {
        ONNX, TORCHSCRIPT -> null
        PROGRAM -> Target.PROGRAM
        PTE -> Target.PTE
        COREML -> Target.COREML
        AOTI -> Target.AOTI
    }

    /** Whether initModelOptimized takes a model given as this file: converted to a .pte on the way, or a .pte as it is */
    val opens: Boolean get() = this == ONNX || this == PROGRAM || this == TORCHSCRIPT || this == PTE

    /** Whether initModel runs this file as it is: the converted formats that are no .pte */
    val runsOnInitModel: Boolean get() = this == COREML || this == AOTI

    companion object {
        /** What convertModel can write */
        val targets: List<ModelFile> = listOf(PROGRAM, PTE, COREML, AOTI)

        /** A model file by its extension, and a `.pt2` by its content (an AOTInductor package or an ExportedProgram); null for others */
        fun of(file: File): ModelFile? = when (ModelKind.of(file.toPath())) {
            ModelKind.ONNX -> ONNX
            ModelKind.PROGRAM -> PROGRAM
            ModelKind.AOTI -> AOTI
            ModelKind.PTE -> PTE
            ModelKind.COREML -> COREML
            ModelKind.TORCHSCRIPT -> TORCHSCRIPT
            null -> null
        }
    }
}
