package org.example.project.components.terminal.initModelOptimized

import modelrt.plan.Route
import modelrt.plan.Rules
import modelrt.plan.Target
import modelrt.runtime.ExecuTorchRuntime
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.ConvertedHome
import org.example.project.components.terminal.conversion.GgufPrograms
import org.example.project.components.terminal.conversion.MlxPrograms
import org.example.project.components.terminal.conversion.ModelConversions
import org.example.project.components.terminal.conversion.ModelFile
import org.example.project.components.terminal.conversion.ModelSource
import org.example.project.components.terminal.conversion.NativeModel
import org.example.project.components.terminal.conversion.OptimOptions
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modelLoaders.ModelCheckFailedException
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ScriptRuns
import org.example.project.components.terminal.window.controller.runtime.ModelSession
import org.example.project.components.terminal.window.controller.runtime.TextModels
import java.io.File

/** What initModelOptimized made of a model */
sealed interface Optimized {
    /** It runs on ExecuTorch, converted and checked */
    data class OnExecuTorch(val model: NativeModel) : Optimized

    /** A text model on its ExecuTorch program, exported from its Hugging Face weights ([TextOptim]); [new]: opened by this call */
    data class TextOnExecuTorch(val session: ModelSession, val new: Boolean) : Optimized

    /**
     * ExecuTorch was ruled out, by the digest or by the conversion: [reasons]. Its ONNX runs on ONNX Runtime instead.
     * [kept]: nothing failed, it is left there because it runs faster ([InitModelOptimized.FASTER_THERE])
     */
    data class OnOnnxRuntime(val source: ModelSource, val reasons: List<String>, val kept: Boolean = false) : Optimized
}

/** The family of calls a program is opened by: what it says of itself, and whether the program's memory is [bounded] ([BoundedPrograms]) */
enum class OptimCall(val init: String, val open: String, val bounded: Boolean) {
    OPTIMIZED("initModelOptimized", "openModelOptimized", false),

    /** The same programs under the same marks; what has to run on ONNX Runtime can't be bounded and is refused */
    BOUNDED("initModelBounded", "openModelBounded", true),
}

/**
 * initModelOptimized: a model on ExecuTorch (its `.pte` + `.ptd`) when it can be, decided from its digest:
 *
 * ```
 * digest (AmieConversion: the ONNX IR and opset, inputs, outputs, operators)
 *   -> plan (AmieConversion's rules: every input given a shape and an example, the routes it can take)
 *     -> when (plan.route(Target.PTE)) {
 *            is Route.Open   -> convert (cached), load, check against the ONNX on ONNX Runtime and with ModelChecks
 *            is Route.Closed -> ONNX Runtime, as initModel runs it, with the reasons said
 *        }
 * ```
 * An ONNX model that computes in 8-bit integers stays on ONNX Runtime and is not converted: ExecuTorch runs their
 * operators on its reference kernels (convertModel still converts one that is asked for).
 *
 * A conversion or a check that fails also sends an ONNX model to ONNX Runtime, and is remembered (by AmieConversion,
 * and in AMP/models/checks.json), so the next open goes there at once. An ExportedProgram or a `.pte` has no ONNX to
 * fall back on: its failure is the answer. initModel runs models as they are; initModelOptimized converts:
 *
 * ```
 * ONNX                   -> ExportedProgram (.pt2) -> .pte + .ptd   AOTI4onnx, then pt2Topte
 * ExportedProgram (.pt2) -> .pte + .ptd                            pt2Topte
 * .pte (+ .ptd)          -> opened as it is
 * GGUF                   -> ExportedProgram (.pt2) -> .pte + .ptd   llm2pte ([GgufPrograms]): a text model
 * ```
 */
object InitModelOptimized {
    /** Why an 8-bit model is not converted: of 45 image models, ExecuTorch took 4 to 290 times as long, 33 at the median */
    const val FASTER_THERE = "it computes in 8-bit integers, which ONNX Runtime runs many times faster than ExecuTorch"

    /** Why a decoder stays there: converted, it has no cache and reads its whole text again for each token */
    const val CACHE_THERE = "it is a text generator that keeps what it read, which ONNX Runtime runs faster than a program without that; its GGUF makes one that keeps it on ExecuTorch"

    /**
     * [what] (an imported model's name or a model file's path) on ExecuTorch, or why not; [say] hears each step. A program
     * marked as checked is opened as [reopen] does, without the digest, the plan and the tests; any other is made and marked
     */
    fun open(what: String, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}, from: String? = null, by: OptimCall = OptimCall.OPTIMIZED): Optimized {
        val mark = markOf(what, options, from, by)
        if (mark != null) native(mark, what, options, say, by)?.let { return it }
        val made = try {
            make(what, options, say, from, by)
        } catch (e: ModelCheckFailedException) {
            // A text model whose program is broken runs as initModel runs it
            if (mark != null && TextModels.has(what.trim())) ModelChecks.optimized(mark, emptyList(), e.reason)
            throw e
        }
        if (mark != null) ModelChecks.optimized(mark, when (made) {
            is Optimized.OnExecuTorch -> made.model.files
            is Optimized.TextOnExecuTorch -> programOf(what, made.session)
            is Optimized.OnOnnxRuntime -> emptyList()
        }, (made as? Optimized.OnOnnxRuntime)?.reasons?.joinToString("; "))
        return made
    }

    /** initModelOptimizedForce: [open] without a test and whatever an earlier one said. It marks nothing: [open] tests what this made */
    fun force(what: String, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}, from: String? = null, by: OptimCall = OptimCall.OPTIMIZED): Optimized = make(what, options, say, from, by, force = true)

    /**
     * openModelOptimized: what [open] made of [what] and marked as checked, opened again with nothing digested, converted or
     * tested. Null when that is ONNX Runtime. Refused without the mark, or when the model or its program has changed since
     */
    fun reopen(what: String, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}, from: String? = null, by: OptimCall = OptimCall.OPTIMIZED): Optimized? {
        fun refused(why: String): Nothing = throw ModelNotCheckedException(what.trim(), why, by.open, by.init)
        val mark = markOf(what, options, from, by) ?: refused("there is no such model")
        if (!ModelChecks.isChecked(mark)) refused(ModelChecks.whyNot(mark) + " with these options")
        val record = ModelChecks.recordOf(mark)!!
        if (record.program == null) return null
        if (!unchanged(record)) refused("its program ${record.program} has changed since it was, or is gone")
        return native(mark, what, options, say, by) ?: text(what, options, say, from, by) ?: refused("the record of its program's check is gone")
    }

    /** What the mark of [what] opened with [options] is kept under; null for what is no model, which [make] refuses in its own words */
    private fun markOf(what: String, options: OptimOptions, from: String?, by: OptimCall): ModelChecks.Target? {
        val name = what.trim()
        val gguf = if (TextModels.has(name)) null else GgufPrograms.find(name)
        // How a text model is exported is part of it: a program of an older Vektor is made again, by initModelOptimized
        val (files, how) = when {
            TextModels.has(name) -> TextModels.folder(name) to TextOptim.EXPORT
            gguf != null -> gguf.file to GgufPrograms.ROUTES
            else -> (ModelChecks.targetOf(name)?.files ?: return null) to ""
        }
        // On the GPU a text model is another program, checked on its own
        val gpu = if (Engine.current.gpu && !by.bounded && how.isNotEmpty() && MlxPrograms.whyNot() == null) listOf(MlxPrograms.ROUTE) else emptyList()
        val asked = listOf(options.inputShape?.contentToString().orEmpty(), options.backend.cliName, options.dtype.cliName, options.sequenceLength, options.dims.toSortedMap(), from?.trim().orEmpty(), how) + gpu
        return ModelChecks.Target(name, ModelChecks.OPTIM + runCatching { files.canonicalPath }.getOrDefault(files.absolutePath) + "|" + asked.joinToString("|"), files)
    }

    private fun filesOf(pte: File): List<File> = listOf(pte) + ExecuTorchRuntime.weightsOf(pte.toPath()).map { it.toFile() }

    private fun unchanged(record: ModelChecks.Record): Boolean =
        File(record.program!!).let { it.isFile && ModelChecks.stampOf(filesOf(it)) == record.programStamp }

    /** The program [mark] names, opened as it is; null when it isn't marked, has changed, or is a text model's */
    private fun native(mark: ModelChecks.Target, what: String, options: OptimOptions, say: (String) -> Unit, by: OptimCall): Optimized? {
        val record = ModelChecks.currentRecord(mark)?.takeIf { it.passed && it.program != null && unchanged(it) } ?: return null
        if (TextModels.has(what.trim()) || GgufPrograms.find(what) != null) return null
        val source = ModelConversions.source(what, by.init)
        val files = filesOf(File(record.program!!))
        if (!ModelChecks.isChecked(targetOf(source, files.first()))) return null
        val model = ModelConversions.open(source.name, files.first(), source.homes, files, source, options, by.bounded)
        if (!held(model)) say("${by.init}: '${source.name}' is already open as #${model.id} (${model.runtime}), that one is used")
        else say("${by.init}: ${source.name}: ${ModelConversions.shown(files.first())}, marked as checked on ${record.at.take(10)}: not converted, not tested")
        return OnExecuTorch(model)
    }

    /** A text model's program; null when [what] is none */
    private fun text(what: String, options: OptimOptions, say: (String) -> Unit, from: String?, by: OptimCall, force: Boolean = false): Optimized? {
        // A text model's ONNX is an ONNX Runtime GenAI build: its program comes from the weights it was built from
        if (TextModels.has(what.trim())) return TextOptim.open(what.trim(), from, say, force, by).let { (session, new) -> Optimized.TextOnExecuTorch(session, new) }
        GgufPrograms.find(what)?.let { gguf ->
            require(options.copy(sequenceLength = OptimOptions().sequenceLength) == OptimOptions()) {
                "${by.init}(\"$what\"): a GGUF takes no inputShape, backend, dtype or dims: its program reads any text up to sequenceLength tokens, the answer included" }
            // Its own default is another model's 128 tokens, which nobody means for a text model
            val tokens = options.sequenceLength.toInt().takeIf { it != OptimOptions().sequenceLength.toInt() }
            return TextOptim.open(gguf, say, tokens, force, by).let { (session, new) -> Optimized.TextOnExecuTorch(session, new) }
        }
        return null
    }

    /** The .pte and .ptd files of the text model [what] */
    private fun programOf(what: String, session: ModelSession): List<File> {
        val name = if (TextModels.has(what.trim())) what.trim() else GgufPrograms.find(what)!!.name
        return filesOf(TextOptim.programOf(session, name))
    }

    private fun make(what: String, options: OptimOptions, say: (String) -> Unit, from: String?, by: OptimCall, force: Boolean = false): Optimized {
        text(what, options, say, from, by, force)?.let { return it }
        val source = ModelConversions.source(what, by.init)
        if (source.format == ModelFile.COREML || source.format == ModelFile.AOTI) throw IllegalArgumentException(
            "${by.init}(\"$what\"): ${source.name} is ${source.format.label}, compiled for its own runtime; initModel(File(\"${source.file.path}\")) runs it as it is")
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
            say("${by.init}: ${source.name}: ${plan.digest}")
            if (fallback && plan.digest.quantized) return Optimized.OnOnnxRuntime(source, listOf(FASTER_THERE), kept = true)
            if (fallback && plan.digest.cache.isNotEmpty()) return Optimized.OnOnnxRuntime(source, listOf(CACHE_THERE), kept = true)
            note = failureNote(source, options, Rules.tolerance(plan.digest, "executorch", options.dtype).toString())
            ModelChecks.currentRecord(note)?.takeIf { !it.passed && !force }?.let { failed ->
                val reason = "its ExecuTorch program failed its check on ${failed.at.take(10)} (${failed.reason}) and was removed; " +
                    "it is converted again when ${source.file.name} or the check changes"
                if (fallback) return OnOnnxRuntime(source, listOf(reason))
                throw ModelCheckFailedException(source.name, reason, recorded = true)
            }
            when (val route = plan.route(Target.PTE)) {
                is Route.Closed -> {
                    if (fallback) return OnOnnxRuntime(source, route.reasons)
                    throw IllegalStateException("${by.init}(\"$what\"): ${source.name} can't run on ExecuTorch: ${route.reasons.joinToString("; ")}")
                }
                is Route.Open -> say("${by.init}: ${source.name}: ${route.steps.joinToString(" -> ")}, inputs ${plan.inputs!!.joinToString { "${it.name} ${it.dtype} ${it.shape}" }}")
            }
        }

        val pte = try {
            ModelConversions.pteOf(source, options) { say("${by.init}: $it") }
        } catch (e: IllegalStateException) {
            if (fallback) return OnOnnxRuntime(source, listOf(e.message ?: "the conversion failed"))
            throw e
        }
        val files = listOf(pte.pte.toFile()) + pte.ptd.map { it.toFile() }
        val target = targetOf(source, files.first())
        // A converted one is checked again whatever an older check said: what failed is noted against its source ([note])
        if (force) Unit
        else if (!converted) ModelChecks.refuseIfFailed(target)
        else if (ModelChecks.recordOf(target)?.passed == false) ModelChecks.forget(target)
        val model = ModelConversions.open(source.name, files.first(), source.homes, files, source, options, by.bounded)
        if (!held(model)) say("${by.init}: '${source.name}' is already open as #${model.id} (${model.runtime}), that one is used")
        if (force) return OnExecuTorch(model)
        try {
            ModelChecks.checked(target, model, say = { say(it.replaceFirst("initModel:", "${by.init}:")) }, before = { steps ->
                // A language model's program declares the most it reads: its answer to that is gigabytes, a short text is asked instead
                if (model.reads != null) null else ModelConversions.verify(source, model.native, options, steps)
            })
        } catch (e: ModelCheckFailedException) {
            model.close()
            // A program that answers wrong is not kept: its files go, a note against its source keeps it from converting again
            if (note != null) {
                ModelChecks.failed(note, e.reason, ModelChecks.recordOf(target)?.steps.orEmpty())
                ModelChecks.forget(target)
                ModelConversions.discard(files + files.first().resolveSibling(files.first().nameWithoutExtension + ".meta.json"), "it failed its check, ${e.reason}")
                say("${by.init}: ${source.name}: its program failed its check and was removed: ${e.reason}")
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

    /** The record a program is checked under: its own file, apart from the source initModel checks */
    internal fun targetOf(source: ModelSource, pte: File): ModelChecks.Target =
        ModelChecks.Target("${source.name} (pte)", "pte:" + runCatching { pte.canonicalPath }.getOrDefault(pte.absolutePath), pte)

    /**
     * Held as initModel holds a model's session: put down to the script calling, and given to the block around it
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
