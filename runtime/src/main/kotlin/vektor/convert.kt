package vektor

import org.example.project.components.terminal.conversion.ModelFile

/**
 * What convertModel converts an ONNX, a `.pt2` (ExportedProgram), a `.pt` (TorchScript) or a GGUF to: `convertModel(File("head.onnx"), convert.PTE, output = File("out"))`; in Java `import vektor.convert`, then `convert.PTE`
 */
@Suppress("ClassName")
enum class convert(internal val file: ModelFile) {
    /** ExecuTorch, its weights in `.ptd` files beside it. initModelOptimized opens it */
    PTE(ModelFile.PTE),

    /** A PyTorch ExportedProgram, the step on the way to the others, so not from a `.pt2`. Nothing opens it as it is */
    PT2(ModelFile.PROGRAM),

    /** CoreML, on a Mac. initModel opens it */
    MLPACKAGE(ModelFile.COREML),

    /** A .pt2 package compiled for this machine by AOTInductor, the ahead-of-time compiler of PyTorch's TorchInductor. initModel opens it */
    AOTI(ModelFile.AOTI),
}
