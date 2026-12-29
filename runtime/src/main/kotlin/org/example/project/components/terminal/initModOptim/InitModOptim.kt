package org.example.project.components.terminal.initModOptim

import modelrt.plan.Route
import modelrt.plan.Rules
import modelrt.plan.Target
import org.example.project.components.terminal.conversion.GgufPrograms
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.ModelFile
import org.example.project.components.terminal.conversion.ModelSource
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ScriptRuns
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import org.example.project.components.terminal.window.controller.runtime.TextModels
import java.io.File

/** What initModOptim made of a model */
sealed interface Optimized {
    /** It runs on ExecuTorch, converted and checked */
    data class OnExecuTorch(val model: NativeModel) : Optimized

    /** A text model on its ExecuTorch program, exported from its Hugging Face weights ([TextOptim]); [new]: opened by this call */
    data class TextOnExecuTorch(val session: ModelSession, val new: Boolean) : Optimized

    /**
     * ExecuTorch was ruled out, by the digest or by the conversion: [reasons]. Its ONNX runs on ONNX Runtime instead.
     * [kept]: nothing failed, it is left there because it runs faster ([InitModOptim.FASTER_THERE])
     */
    data class OnOnnxRuntime(val source: ModelSource, val reasons: List<String>, val kept: Boolean = false) : Optimized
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
 * An ONNX model that computes in 8-bit integers stays on ONNX Runtime and is not converted: ExecuTorch runs their
 * operators on its reference kernels (convertMod still converts one that is asked for).
 *
 * A conversion or a check that fails also sends an ONNX model to ONNX Runtime, and is remembered (by AmieConversion,
 * and in AMP/models/checks.json), so the next open goes there at once. An ExportedProgram or a `.pte` has no ONNX to
 * fall back on: its failure is the answer. initMod runs models as they are; initModOptim converts:
 *
 * ```
 * ONNX                   -> ExportedProgram (.pt2) -> .pte + .ptd   AOTI4onnx, then pt2Topte
 * ExportedProgram (.pt2) -> .pte + .ptd                            pt2Topte
 * .pte (+ .ptd)          -> opened as it is
 * GGUF                   -> ExportedProgram (.pt2) -> .pte + .ptd   llm2pte ([GgufPrograms]): a text model
 * ```
 */
object InitModOptim {
    /** Why an 8-bit model is not converted: of 45 image models, ExecuTorch took 4 to 290 times as long, 33 at the median */
    const val FASTER_THERE = "it computes in 8-bit integers, which ONNX Runtime runs many times faster than ExecuTorch"

    /** [what] (an imported model's name or a model file's path) on ExecuTorch, or why not; [say] hears each step */
    fun open(what: String, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}, from: String? = null): Optimized {
        // A text model's ONNX is an ONNX Runtime GenAI build: its program comes from the weights it was built from
        if (TextModels.has(what.trim())) return TextOptim.open(what.trim(), from, say).let { (session, new) -> Optimized.TextOnExecuTorch(session, new) }
        GgufPrograms.find(what)?.let { gguf ->
            require(options.copy(sequenceLength = OptimOptions().sequenceLength) == OptimOptions()) {
                "initModOptim(\"$what\"): a GGUF takes no inputShape, backend, dtype or dims: its program reads any text up to sequenceLength tokens, the answer included" }
            // Its own default is another model's 128 tokens, which nobody means for a text model
            val tokens = options.sequenceLength.toInt().takeIf { it != OptimOptions().sequenceLength.toInt() }
            return TextOptim.open(gguf, say, tokens).let { (session, new) -> Optimized.TextOnExecuTorch(session, new) }
        }
        val source = ModelConversions.source(what, "initModOptim")
        if (source.format == ModelFile.COREML || source.format == ModelFile.AOTI) throw IllegalArgumentException(
            "initModOptim(\"$what\"): ${source.name} is ${source.format.label}, compiled for its own runtime; initMod(\"${source.file.path}\") runs it as it is")
        val fallback = source.format == ModelFile.ONNX
        val converted = source.format != ModelFile.PTE
        var note: ModelChecks.Target? = null

        // A .pte is taken as it is; the others are digested and planned
        if (converted) {
            // No converters, or none of their Python environments: said, and the ONNX runs as it is
            val plan = try {
                ModelConversions.plan(source, options)
            } catch (e: IllegalStateException) {
                if (fallback) return OnOnnxRuntime(source, listOf(e.message ?: "its digest failed"))
                throw e
            }
            say("initModOptim: ${source.name}: ${plan.digest}")
            if (fallback && plan.digest.quantized) return Optimized.OnOnnxRuntime(source, listOf(FASTER_THERE), kept = true)
            note = failureNote(source, options, Rules.tolerance(plan.digest, "executorch", options.dtype).toString())
            ModelChecks.currentRecord(note)?.takeIf { !it.passed }?.let { failed ->
                val reason = "its ExecuTorch program failed its check on ${failed.at.take(10)} (${failed.reason}) and was removed; " +
                    "it is converted again when ${source.file.name} or the check changes"
                if (fallback) return OnOnnxRuntime(source, listOf(reason))
                throw ModelCheckFailedException(source.name, reason, recorded = true)
            }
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
        // A converted one is checked again whatever an older check said: what failed is noted against its source ([note])
        if (!converted) ModelChecks.refuseIfFailed(target)
        else if (ModelChecks.recordOf(target)?.passed == false) ModelChecks.forget(target)
        val model = ModelConversions.open(source.name, files.first(), source.homes, files, source, options)
        if (!held(model)) say("initModOptim: '${source.name}' is already open as #${model.id} (${model.runtime}), that one is used")
        try {
            ModelChecks.checked(target, model, say = { say(it.replaceFirst("initMod:", "initModOptim:")) }, before = { steps ->
                ModelConversions.verify(source, model.native, options, steps)
            })
        } catch (e: ModelCheckFailedException) {
            model.close()
            // A program that answers wrong is not kept: its files go, a note against its source keeps it from converting again
            if (note != null) {
                ModelChecks.failed(note, e.reason, ModelChecks.recordOf(target)?.steps.orEmpty())
                ModelChecks.forget(target)
                ModelConversions.discard(files + files.first().resolveSibling(files.first().nameWithoutExtension + ".meta.json"), "it failed its check, ${e.reason}")
                say("initModOptim: ${source.name}: its program failed its check and was removed: ${e.reason}")
            }
            if (fallback) return OnOnnxRuntime(source, listOf("its ExecuTorch program failed its check: ${e.reason}"))
            throw e
        }
        return OnExecuTorch(model)
    }

    /**
     * Where a failed check of [source]'s program is noted once the program is removed: by the program's path, the
     * tolerance it was held to and the options; stamped with the source's files, so a changed source or check tries again
     */
    internal fun failureNote(source: ModelSource, options: OptimOptions, tolerance: String): ModelChecks.Target {
        val pte = File(ModelConversions.homeOf(source, ModelFile.PTE), ModelConversions.fileNameOf(source, ModelFile.PTE, options))
        return ModelChecks.Target("${source.name} (pte)", "pte-failed:" + runCatching { pte.canonicalPath }.getOrDefault(pte.absolutePath) + "|" + tolerance, source.file)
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
