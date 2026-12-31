package vektor

import org.example.project.components.terminal.conversion.ModelFile

/**
 * What convertMod converts an ONNX, a `.pt2` (ExportedProgram), a `.pt` (TorchScript) or a GGUF to: `convertMod(File("head.onnx"), vektor.convert.PTE, output = File("out"))`; in Java `import vektor.convert`, then `convert.PTE`
 */
@Suppress("ClassName")
enum class convert(internal val file: ModelFile) {
    /** ExecuTorch, its weights in `.ptd` files beside it. initModOptim opens it */
    PTE(ModelFile.PTE),

    /** A PyTorch ExportedProgram, the step on the way to the others, so not from a `.pt2`. Nothing opens it as it is */
    PT2(ModelFile.PROGRAM),

    /** CoreML, on a Mac. initMod opens it */
    MLPACKAGE(ModelFile.COREML),

    /** An AOTInductor package, compiled for this machine. initMod opens it */
    AOTI(ModelFile.AOTI),
}
