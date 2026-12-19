package org.example.project.components.terminal.conversion

import modelrt.ModelKind
import modelrt.plan.Target
import java.io.File

/**
 * The files AmieConversion reads and writes, and who runs each:
 *
 * ```
 * model.onnx ──AOTI4onnx──▶ program.pt2 ──pt2Topte─────▶ model.pte + model.ptd   ExecuTorch: initModOptim
 *     │                                  └──pt2ToMlmodel─▶ model.mlpackage       CoreML (macOS): initMod
 *     └──AOTI4onnx --format aoti──▶ compiled .pt2                                 AOTInductor (libtorch): initMod
 * ```
 * initModOptim converts to a .pte and runs it; convertMod writes any of them; initMod runs what convertMod wrote that
 * is no .pte. A `.pte`, an `.mlpackage` and an AOTInductor `.pt2` are compiled: nothing converts out of them.
 */
enum class ModelFile(
    /** As convertMod's `to` and the messages name it */
    val word: String,
    /** The extension of the file written */
    val extension: String,
    /** What else convertMod's `to` takes for it */
    val aliases: Set<String>,
    val label: String,
) {
    ONNX("onnx", "onnx", emptySet(), "ONNX"),
    /** torch.export's ExportedProgram: what every converter of AmieConversion shares */
    PROGRAM("pt2", "pt2", setOf("program", "exportedprogram"), "an ExportedProgram (.pt2)"),
    /** An ExecuTorch program; its weights in a `.ptd` beside it */
    PTE("pte", "pte", setOf("executorch"), "ExecuTorch (.pte + .ptd)"),
    COREML("mlpackage", "mlpackage", setOf("coreml"), "CoreML (.mlpackage)"),
    /** An AOTInductor package, compiled for libtorch */
    AOTI("aoti", "pt2", setOf("aotinductor"), "an AOTInductor package (.pt2)");

    /** The kind modelrt knows it as */
    val kind: ModelKind get() = when (this) {
        ONNX -> ModelKind.ONNX
        PROGRAM -> ModelKind.PROGRAM
        PTE -> ModelKind.PTE
        COREML -> ModelKind.COREML
        AOTI -> ModelKind.AOTI
    }

    /** The target modelrt's plan has for it; null for ONNX, which nothing converts to */
    val target: Target? get() = when (this) {
        ONNX -> null
        PROGRAM -> Target.PROGRAM
        PTE -> Target.PTE
        COREML -> Target.COREML
        AOTI -> Target.AOTI
    }

    /** Whether initModOptim takes a model given as this file: converted to a .pte on the way, or a .pte as it is */
    val opens: Boolean get() = this == ONNX || this == PROGRAM || this == PTE

    /** Whether initMod runs this file as it is: the converted formats that are no .pte */
    val runsOnInitMod: Boolean get() = this == COREML || this == AOTI

    companion object {
        /** What convertMod can write */
        val targets: List<ModelFile> = listOf(PROGRAM, PTE, COREML, AOTI)

        /** convertMod's `to`: a target's word or one of its aliases, any case */
        fun target(to: String): ModelFile {
            val word = to.trim().lowercase().removePrefix(".")
            return targets.firstOrNull { word == it.word || word in it.aliases }
                ?: throw IllegalArgumentException("convertMod can't convert to \"$to\"; it converts to ${targets.joinToString { "\"${it.word}\" (${it.label})" }}")
        }

        /** A model file by its extension, and a `.pt2` by its content (an AOTInductor package or an ExportedProgram); null for others */
        fun of(file: File): ModelFile? = when (ModelKind.of(file.toPath())) {
            ModelKind.ONNX -> ONNX
            ModelKind.PROGRAM -> PROGRAM
            ModelKind.AOTI -> AOTI
            ModelKind.PTE -> PTE
            ModelKind.COREML -> COREML
            // TorchScript runs as it is on initMod (DJL's PyTorch); nothing here converts it
            ModelKind.TORCHSCRIPT, null -> null
        }
    }
}
