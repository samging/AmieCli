package org.example.project.components.terminal.initModOptim

import modelrt.plan.Route
import modelrt.plan.Target
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.ModelFile
import org.example.project.components.terminal.conversion.ModelSource
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ScriptRuns
import java.io.File

/** What initModOptim made of a model */
sealed interface Optimized {
    /** It runs on ExecuTorch, converted and checked */
    data class OnExecuTorch(val model: NativeModel) : Optimized

    /** ExecuTorch was ruled out, by the digest or by the conversion: [reasons]. Its ONNX runs on ONNX Runtime instead */
    data class OnOnnxRuntime(val source: ModelSource, val reasons: List<String>) : Optimized
}

/**
 * initModOptim: a model on ExecuTorch (its `.pte` + `.ptd`) when it can be, decided from its digest:
 *
 * ```
 * digest (AmieConversion: the ONNX IR and opset, inputs, outputs, operators)
 *   -> plan (AmieConversion's rules: every input given a shape and an example, the routes it can take)
 *     -> when (plan.route(Target.PTE)) {
 *            is Route.Open   -> convert (cached), load, check against the ONNX on ONNX Runtime and with ModelChecks
 *            is Route.Closed -> ONNX Runtime, as initMod runs it, with the reasons said
 *        }
 * ```
 * A conversion or a check that fails also sends an ONNX model to ONNX Runtime, and is remembered (by AmieConversion,
 * and in AMP/models/checks.json), so the next open goes there at once. An ExportedProgram or a `.pte` has no ONNX to
 * fall back on: its failure is the answer. initMod runs models as they are; initModOptim converts:
 *
 * ```
 * ONNX                   -> ExportedProgram (.pt2) -> .pte + .ptd   AOTI4onnx, then pt2Topte
 * ExportedProgram (.pt2) -> .pte + .ptd                            pt2Topte
 * .pte (+ .ptd)          -> opened as it is
 * ```
 */
object InitModOptim {
    /** [what] (an imported model's name or a model file's path) on ExecuTorch, or why not; [say] hears each step */
    fun open(what: String, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}): Optimized {
        val source = ModelConversions.source(what, "initModOptim")
        if (source.format == ModelFile.COREML || source.format == ModelFile.AOTI) throw IllegalArgumentException(
            "initModOptim(\"$what\"): ${source.name} is ${source.format.label}, compiled for its own runtime; initMod(\"${source.file.path}\") runs it as it is")
        val fallback = source.format == ModelFile.ONNX

        // A .pte is taken as it is; the others are digested and planned
        if (source.format != ModelFile.PTE) {
            val plan = ModelConversions.plan(source, options)
            say("initModOptim: ${source.name}: ${plan.digest}")
            when (val route = plan.route(Target.PTE)) {
                is Route.Closed -> {
                    if (fallback) return OnOnnxRuntime(source, route.reasons)
                    throw IllegalStateException("initModOptim(\"$what\"): ${source.name} can't run on ExecuTorch: ${route.reasons.joinToString("; ")}")
                }
                is Route.Open -> say("initModOptim: ${source.name}: ${route.steps.joinToString(" -> ")}, inputs ${plan.inputs!!.joinToString { "${it.name} ${it.dtype} ${it.shape}" }}")
            }
        }

        val pte = try {
            ModelConversions.pteOf(source, options) { say("initModOptim: $it") }
        } catch (e: IllegalStateException) {
            if (fallback) return OnOnnxRuntime(source, listOf(e.message ?: "the conversion failed"))
            throw e
        }
        val files = listOf(pte.pte.toFile()) + pte.ptd.map { it.toFile() }
        val target = targetOf(source, files.first())
        try {
            ModelChecks.refuseIfFailed(target)
        } catch (e: ModelCheckFailedException) {
            if (fallback) return OnOnnxRuntime(source, listOf("its ExecuTorch program failed its check before: ${e.reason}"))
            throw e
        }
        val model = ModelConversions.open(source.name, files.first(), source.homes, files, source, options)
        if (!held(model)) say("initModOptim: '${source.name}' is already open as #${model.id} (${model.runtime}), that one is used")
        try {
            ModelChecks.checked(target, model, say = { say(it.replaceFirst("initMod:", "initModOptim:")) }, before = { steps ->
                ModelConversions.verify(source, model.native, options, steps)
            })
        } catch (e: ModelCheckFailedException) {
            model.close()
            if (fallback) return OnOnnxRuntime(source, listOf("its ExecuTorch program failed its check: ${e.reason}"))
            throw e
        }
        return OnExecuTorch(model)
    }

    private fun OnOnnxRuntime(source: ModelSource, reasons: List<String>) = Optimized.OnOnnxRuntime(source, reasons)
    private fun OnExecuTorch(model: NativeModel) = Optimized.OnExecuTorch(model)

    /** The record a program is checked under: its own file, apart from the source initMod checks */
    internal fun targetOf(source: ModelSource, pte: File): ModelChecks.Target =
        ModelChecks.Target("${source.name} (pte)", "pte:" + runCatching { pte.canonicalPath }.getOrDefault(pte.absolutePath), pte)

    /**
     * Held as initMod holds a model's session: put down to the script calling, and given to the block around it
     * (ortClosable closes what it opened, ortStatic keeps it, a model open before the block is used and left open).
     * Whether this call opened it
     */
    internal fun held(model: NativeModel): Boolean {
        val new = model.handedOut()
        OrtScopes.opened(model, new)
        ScriptRuns.opened("native:${model.id}")
        return new
    }
}
