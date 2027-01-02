package org.example.project.components.terminal.conversion

import org.example.project.FormerName
import org.example.project.util.deleteTree
import org.example.project.util.treeFiles
import modelrt.ModelKind
import modelrt.ModelPipeline
import modelrt.convert.ConversionCache
import modelrt.convert.ConversionException
import modelrt.convert.ConverterLayout
import modelrt.convert.ExportDType
import modelrt.convert.PteBackend
import modelrt.convert.PteFiles
import modelrt.plan.ModelPlan
import modelrt.plan.Route
import modelrt.plan.Shapes
import modelrt.plan.Target
import modelrt.runtime.RuntimeModel
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormats
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelText
import org.example.project.components.terminal.window.controller.modules.hasModule
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.components.terminal.window.controller.util.ModelMemory
import modelrt.runtime.ExecuTorchRuntime
import java.io.File
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

/**
 * How initModelOptimized and convertModel convert. Shapes are static once converted: [inputShape] pins the first input, and
 * every open dimension is given a size by AmieConversion's rules from the model's digest (the batch 1, a token
 * input's sequence [sequenceLength], a dimension named in [dims] its size)
 */
data class OptimOptions(
    val inputShape: LongArray? = null,
    val backend: PteBackend = PteBackend.XNNPACK,
    val dtype: ExportDType = ExportDType.FLOAT32,
    val sequenceLength: Long = 128,
    val dims: Map<String, Long> = emptyMap(),
) {
    /** What the rules give open dimensions */
    val shapes: Shapes get() = Shapes(sequence = sequenceLength, dims = dims, first = inputShape?.toList())

    companion object {
        /** From the words a script gives: backend "xnnpack" or "portable", dtype "float32", "float16" or "bfloat16" */
        fun of(inputShape: LongArray?, backend: String, dtype: String, sequenceLength: Int = 128, dims: Map<String, Int> = emptyMap()): OptimOptions = OptimOptions(
            inputShape?.also { shape -> require(shape.isNotEmpty() && shape.all { it > 0 }) { "inputShape takes sizes above 0, got ${shape.toList()}" } },
            PteBackend.entries.firstOrNull { it.cliName.equals(backend.trim(), ignoreCase = true) }
                ?: throw IllegalArgumentException("backend \"$backend\" is none of ${PteBackend.entries.joinToString { "\"${it.cliName}\"" }}"),
            ExportDType.entries.firstOrNull { it.cliName.equals(dtype.trim(), ignoreCase = true) }
                ?: throw IllegalArgumentException("dtype \"$dtype\" is none of ${ExportDType.entries.joinToString { "\"${it.cliName}\"" }}"),
            sequenceLength.also { require(it > 0) { "sequenceLength takes a size above 0, got $it" } }.toLong(),
            dims.mapValues { (k, v) -> require(v > 0) { "dims[$k] takes a size above 0, got $v" }; v.toLong() },
        )
    }

    override fun equals(other: Any?): Boolean = other is OptimOptions && inputShape.contentEquals(other.inputShape) && backend == other.backend &&
        dtype == other.dtype && sequenceLength == other.sequenceLength && dims == other.dims
    override fun hashCode(): Int = listOf(inputShape?.contentHashCode() ?: 0, backend, dtype, sequenceLength, dims).hashCode()
}

/** A model file initModelOptimized or convertModel starts from: [homes] are where its config.json and tokenizer are looked for */
data class ModelSource(val name: String, val file: File, val format: ModelFile, val homes: List<File>)

/** What convertModel wrote: [file] is the model, [files] every file of it (a `.pte` and its `.ptd`), [checks] how it was checked */
data class ConvertedModel(val file: File, val format: ModelFile, val files: List<File>, val checks: List<String>) {
    override fun toString(): String = files.joinToString(", ") { it.path }
}

/**
 * Every conversion of AmieCli, in one place: AmieConversion's converters (each in its own Python environment) and its
 * native runtimes (ExecuTorch, CoreML, AOTInductor), behind modelrt's [ModelPipeline]. What a conversion makes is kept in
 * `AMP/models/<type>/<name>` with a record of its source ([kept]); the ExportedProgram an ONNX goes through is cached by
 * modelrt in `~/.cache/modelrt` (`MODELRT_CACHE_DIR`). A model is converted once and a later open starts no Python.
 * initModelOptimized, convertModel and initModel (for a converted CoreML or AOTI model) all go through here.
 *
 * The converters are found at `-Dmodelrt.root`, `MODELRT_ROOT`, a parent of the working directory or
 * `~/.local/share/modelrt/addOn` (modelrt's own search), else in vektor's add-on folder, where install.sh clones them
 * (`~/.local/share/vektor/addOn/converters`), or at `~/GitHubRepository/AmieConversion`: the one whose Python
 * environments are made, the add-on first. Where each converter and its environment are in there is what its
 * `installerGlobal.json` says, read again when it changes.
 */
object ModelConversions {
    /** The checkout looked at when modelrt's own search finds none */
    val checkout: File get() = File(System.getProperty("user.home"), "GitHubRepository/AmieConversion")

    /** Where install.sh clones the converters (sharedLibrariesImport.sh) */
    val addOn: File get() = (System.getenv("XDG_DATA_HOME") ?: File(System.getProperty("user.home"), ".local/share").path).let { share ->
        FormerName.or(File(share, "vektor/addOn/converters"), File(share, "amie/addOn/amieConvertor"))
    }

    /** The layout of the converters; tests hand in another */
    @Volatile internal var layout: () -> ConverterLayout = ::discoverLayout

    @Volatile private var made: ModelPipeline? = null

    /**
     * The pipeline, made on first use: finding the converters fails only when a conversion or a runtime is asked for. It is
     * made anew once installerGlobal.json has changed; what runs on the one before goes on
     */
    val pipeline: ModelPipeline
        get() = current() ?: synchronized(this) {
            current() ?: ModelPipeline(layout(), ConversionCache.default()).also { made = it }
        }

    private fun current(): ModelPipeline? = made?.takeIf { it.layout.isCurrent }

    /**
     * What runs a model that is converted already. Its libraries come with modelrt, so it needs no converters: without them it
     * is a pipeline that finds none where the add-on would be, and isn't kept, for they may be fetched while this runs
     */
    val runners: ModelPipeline
        get() = try {
            pipeline
        } catch (_: ConversionException) {
            // Not ConverterLayout.of: an installerGlobal.json that can't be read is no reason not to run a converted model
            val none = addOn.toPath()
            ModelPipeline(ConverterLayout(none.resolve(ConverterLayout.ONNX), none.resolve(ConverterLayout.PTE), none.resolve(ConverterLayout.COREML), none), ConversionCache.default())
        }

    /** Forgets the pipeline, so the next use finds the converters again */
    internal fun reset() = synchronized(this) { made = null }

    fun discoverLayout(): ConverterLayout = try {
        ConverterLayout.discover()
    } catch (e: ConversionException) {
        val found = listOf(addOn, checkout).map(File::toPath).filter(ConverterLayout::isRoot).map(ConverterLayout::of)
        // A fresh clone has no Python environments yet (setupEnvs.sh makes them): one that has them goes first
        found.firstOrNull { it.pteEnv.python.toFile().canExecute() } ?: found.firstOrNull()
            ?: throw ConversionException("${e.message}; nor are they at ${addOn.path} (${fetching()} puts them there) or ${checkout.path}")
    }

    /** What fetches the converters: the script an install of vektor holds, a release zip too */
    private fun fetching(): String = vektor.home()?.let { File(it, "sharedLibrariesImport.sh") }?.takeIf(File::isFile)
        ?.let { "bash \"${it.path}\" --envs" } ?: "install.sh"

    // ---- Which runtimes run here ----

    /** Why a model of [format] can't run on this machine, null when it can: AmieConversion's answer */
    fun runtimeMissing(format: ModelFile): String? = try {
        runners.unavailable(format.kind)
    } catch (e: ConversionException) {
        "AmieConversion isn't here: ${e.message}"
    }

    /** The weights (.ptd) among a .pte's files */
    private fun ptdOf(files: List<File>): List<Path> = files.filter { it.extension.equals("ptd", true) }.map(File::toPath)

    /** [file], a compiled model (.pte, .mlpackage, AOTInductor .pt2), on the runtime of its format, converting nothing */
    fun load(file: File): RuntimeModel {
        val format = ModelFile.of(file) ?: throw IllegalArgumentException("${file.name} is no model a native runtime runs")
        runtimeMissing(format)?.let { throw IllegalStateException("${file.name} is ${format.label}, which can't run here: $it") }
        return runners.load(file.toPath())
    }

    /**
     * [file] opened as initModel opens a model: on its runtime, as a [NativeModel] named [name] with the labels of
     * [homes]' config.json, listed as open until it is closed. The model already open on the same files is returned
     * instead of a second one ([NativeSessions.acquire]); [NativeModel.handedOut] tells the two apart. [bounded]: a .pte with
     * its weights mapped from a file ([BoundedPrograms]), another session than the one that has them in memory
     */
    fun open(name: String, file: File, homes: List<File>, files: List<File> = listOf(file), source: ModelSource? = null, options: OptimOptions? = null, bounded: Boolean = false): NativeModel =
        NativeSessions.acquire(files, bounded) { load(name, file, homes, files, source, options, bounded) }

    private fun load(name: String, file: File, homes: List<File>, files: List<File>, source: ModelSource?, options: OptimOptions?, bounded: Boolean): NativeModel {
        val (native, grew) = try {
            // A .pte with the .ptd files it was given; anything else on the runtime of its format
            ModelMemory.measuring { if (files.first().extension.equals("pte", true)) ProgramFiles(files.first(), ptdOf(files).map(Path::toFile)).open(bounded) else load(file) }
        } catch (e: IllegalStateException) {
            throw e
        } catch (e: Exception) {
            throw IllegalStateException("$name: ${file.name} could not be loaded: ${e.message}", e)
        }
        return NativeModel(name, file, files, source, options, native, ModelText.labels(homes), homes, bounded).also {
            // An .mlpackage is a folder
            ModelMemory.remember(it, grew, files.sumOf { f -> f.treeFiles().sumOf(File::length) }, mapped = bounded)
        }
    }

    // ---- What a name means ----

    /**
     * The model file [what] names: an imported model (its ONNX, else a compiled model, else an ExportedProgram in its
     * folder) or a file or folder by its path. [caller] names the function in a refusal. What isn't one of those is
     * refused, with the way to it
     */
    /**
     * Why a text model (AMP/models/text) isn't converted, from its own digest: they are ONNX Runtime GenAI builds, a
     * decoder with its KV cache as inputs and 4-bit weights (com.microsoft's MatMulNBits), which the ONNX-to-PyTorch
     * converter has no handler for
     */
    private fun textModelRefusal(name: String, caller: String): String {
        val folder = TextModels.folder(name)
        val onnx = folder?.let { File(it, "model.onnx") }?.takeIf { it.isFile }
        val genai = folder?.let { File(it, "genai_config.json").isFile } == true
        val reasons = onnx?.let { f -> runCatching { modelrt.plan.Rules.problems(pipeline.digest(f.toPath()), Target.PTE) }.getOrNull() }.orEmpty()
        val what = if (genai) "an ONNX Runtime GenAI build (a decoder that takes its KV cache as inputs, with 4-bit weights)" else "a text model the app runs as a whole"
        return "$caller(\"$name\"): it is $what, which isn't converted to ExecuTorch" +
            (if (reasons.isEmpty()) "" else ": " + reasons.joinToString("; ")) +
            ". initModel(\"$name\") runs it on ONNX Runtime, which is what it was built for"
    }

    fun source(what: String, caller: String): ModelSource {
        val name = what.trim()
        require(name.isNotEmpty()) { "$caller needs a model's name or path" }
        if (name.endsWith(".jar", ignoreCase = true)) throw IllegalArgumentException("$caller(\"$name\"): a package jar is code, not a model; initModel(\"$name\") opens it")
        val imported = ImportedModels.folder(name)?.takeIf { it.isDirectory }
        val (location, top) = when {
            imported != null -> imported to imported
            ImportedModels.looksLikePath(name) || ModelFile.of(File(name)) != null -> ImportedModels.expand(name).let { it to it.takeIf(File::isDirectory) }
            TextModels.has(name) -> throw IllegalArgumentException(textModelRefusal(name, caller))
            hasModule(name) -> throw IllegalArgumentException(
                "$caller(\"$name\"): it is an intent model the app built, a head over a shared encoder, not one ONNX file to convert; initModel(\"$name\") opens it")
            else -> throw IllegalArgumentException("$caller(\"$name\"): no model of that name in ${ImportedModels.dir} and no file at that path")
        }
        require(location.exists()) { "$caller(\"$name\"): no model at ${location.path}" }
        val file = if (location.isDirectory && ModelFile.of(location) == null) modelIn(location) ?: throw IllegalArgumentException(
            "$caller(\"$name\"): ${location.path} has no ONNX, ExportedProgram (.pt2), TorchScript (.pt) or compiled (.pte, .mlpackage, AOTInductor .pt2) model") else location
        val format = ModelFile.of(file) ?: throw IllegalArgumentException(
            "$caller(\"$name\"): ${file.name} is no model it converts; it takes ONNX, an ExportedProgram (.pt2), TorchScript (.pt), a GGUF or a .pte")
        val shown = if (imported != null) name else typedNameOf(file) ?: file.nameWithoutExtension
        return ModelSource(shown, file, format, ImportedModels.homesOf(file, top))
    }

    /** The name of the model [file] is part of, when it is in `AMP/models/<type>/<name>`: given by its path, it is still that model */
    private fun typedNameOf(file: File): String? {
        val path = file.absoluteFile.normalize()
        return ModelFolders.amp.typed.firstNotNullOfOrNull { dir ->
            path.relativeToOrNull(dir.absoluteFile.normalize())?.invariantSeparatorsPath?.takeIf { !it.startsWith("..") && '/' in it }?.substringBefore('/')
        }
    }

    /** The model of a folder: its ONNX first (what the others are converted from), then a compiled model, then an ExportedProgram, then TorchScript */
    private fun modelIn(dir: File): File? {
        ModelFormats.scan(dir).candidatesInFormat(ModelFormat.ONNX).firstOrNull()?.let { return it.file }
        val found = dir.walkTopDown().maxDepth(3).onEnter { it == dir || ModelFile.of(it) == null }
            .filter { it != dir && ModelFile.of(it) != null }.toList().sortedBy { it.path }
        return listOf(ModelFile.PTE, ModelFile.COREML, ModelFile.AOTI, ModelFile.PROGRAM).firstNotNullOfOrNull { f -> found.firstOrNull { ModelFile.of(it) == f } }
            // A .pt may be weights alone, which the scan tells apart
            ?: ModelFormats.scan(dir).candidatesInFormat(ModelFormat.TORCHSCRIPT).firstOrNull()?.file
    }

    // ---- Where a model can go ----

    /**
     * [source]'s digest and the rules' answer for each target, with [options]: initModelOptimized and convertModel decide
     * with a `when` on its routes. Starts no conversion; ONNX is digested in Python once, then from the cache
     */
    fun plan(source: ModelSource, options: OptimOptions = OptimOptions()): ModelPlan = try {
        pipeline.plan(source.file.toPath(), options.shapes, options.dtype, options.backend)
    } catch (e: ConversionException) {
        throw IllegalStateException("${source.name}: its digest failed: ${e.message}", e)
    }

    // ---- Conversions, kept in AMP/models/<type>/<name> ----

    /** The type folder a model of [format] is kept in */
    fun typeOf(format: ModelFile): ModelFolders.ModelType = when (format) {
        ModelFile.ONNX -> ModelFolders.ModelType.ONNX
        ModelFile.PROGRAM -> ModelFolders.ModelType.PT2
        ModelFile.TORCHSCRIPT -> ModelFolders.ModelType.PT
        ModelFile.PTE -> ModelFolders.ModelType.PTD_PTE
        ModelFile.COREML -> ModelFolders.ModelType.MLPACKAGE
        ModelFile.AOTI -> ModelFolders.ModelType.AOTI
    }

    /**
     * The file [source] converted to [target] with [options] is kept as: `<name>.<ext>` with the default options, else
     * named by what differs (`<name>-portable.pte`, `<name>-float16-seq256.pte`), so each is kept beside the others and
     * asking for one never replaces another
     */
    fun fileNameOf(source: ModelSource, target: ModelFile, options: OptimOptions): String {
        val d = OptimOptions()
        val parts = buildList {
            options.inputShape?.let { add("shape" + it.joinToString("x")) }
            if (options.backend != d.backend) add(options.backend.cliName)
            if (options.dtype != d.dtype) add(options.dtype.cliName)
            if (options.sequenceLength != d.sequenceLength) add("seq${options.sequenceLength}")
            options.dims.toSortedMap().forEach { (k, v) -> add("$k$v") }
        }
        // The backend is the .pte's alone: another target is the same file whatever it says
        val shown = if (target == ModelFile.PTE) parts else parts - options.backend.cliName
        return source.name + shown.joinToString("") { "-$it" } + "." + target.extension
    }

    /** Where [source] converted to [target] is kept: `AMP/models/<type>/<name>` */
    fun homeOf(source: ModelSource, target: ModelFile): File = ConvertedHome.homeOf(ModelFolders.amp, typeOf(target), source.name)

    /** What a conversion into a place gave: its [files], the model first, and whether it was [converted] now or found */
    data class Kept(val files: List<File>, val converted: Boolean)

    /**
     * The ExecuTorch files of [source]: kept in `AMP/models/ptdPte/<name>`, converted (ONNX -> ExportedProgram -> .pte +
     * .ptd, an ExportedProgram -> .pte + .ptd) only when none is there or its source really changed; a .pte is taken as
     * it is with the .ptd beside it. [say] hears what was done
     */
    fun pteOf(source: ModelSource, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}): PteFiles = when (source.format) {
        ModelFile.ONNX, ModelFile.PROGRAM, ModelFile.TORCHSCRIPT -> kept(source, ModelFile.PTE, options, homeOf(source, ModelFile.PTE), say, fileNameOf(source, ModelFile.PTE, options)).files.let { files ->
            PteFiles(files.first().toPath(), files.filter { it.extension.equals("ptd", true) }.map(File::toPath))
        }
        ModelFile.PTE -> PteFiles(source.file.toPath(), ExecuTorchRuntime.weightsOf(source.file.toPath()))
        ModelFile.COREML, ModelFile.AOTI -> throw IllegalArgumentException(
            "${source.name} is ${source.format.label}, which is compiled: nothing converts out of it, and initModel(File(\"${source.file.path}\")) runs it as it is")
    }

    /**
     * [source] as [target] in [dir], as `<name>.<ext>` (or [fileName]), with the record of its source beside it
     * ([ConvertedHome]). What is there is used, never converted again, while its source is the one it was converted from
     * with these [options]; a model there with no record (put there by hand) is used as it is. Otherwise it is converted
     * in `.converting-<name>` beside it and moved into place, replacing the one before. The ExportedProgram an ONNX goes
     * through is cached by modelrt; the result is kept here alone. Every conversion and change is in AMP/models/changes.log
     */
    fun kept(source: ModelSource, target: ModelFile, options: OptimOptions, dir: File, say: (String) -> Unit = {}, fileName: String = "${source.name}.${target.extension}"): Kept =
        ConvertedHome.locked(File(dir, fileName)) {
            val folders = ModelFolders.amp
            val model = File(dir, fileName)
            val where = shown(model)
            val base = source.file.absoluteFile.parentFile
            val sourceFiles = sourceFilesOf(source)
            val asked = ConvertedHome.Options.of(options)
            val record = ConvertedHome.read(model)
            if (model.exists()) {
                if (record == null) {
                    say("${source.name}: $where was put there without a record of its source, it is used as it is and never converted")
                    return@locked Kept(filesOf(model, target), false)
                }
                // The converter once wrote no .ptd for a model without weights, and the runtime refuses an XNNPACK program that has none
                val unweighted = target == ModelFile.PTE && asked.backend == PteBackend.XNNPACK.cliName && record.files.none { it.endsWith(".ptd", true) }
                val state = if (unweighted) ConvertedHome.Staleness.Changed(listOf("it was converted without a .ptd, which the runtime asks for"))
                    else ConvertedHome.staleness(record, base, sourceFiles, asked)
                when (state) {
                    ConvertedHome.Staleness.Current -> {
                        say("${source.name}: $where, converted ${record.convertedAt.take(10)} from ${record.sourceFiles.joinToString { it.path }}, unchanged since: not converted")
                        return@locked Kept(record.files.map { File(dir, it) }, false)
                    }
                    is ConvertedHome.Staleness.Touched -> {
                        ConvertedHome.write(model, state.record)
                        folders.logChange("checked  $where: ${state.files.joinToString()} touched, its content the same (SHA-256): not converted")
                        say("${source.name}: $where: ${state.files.joinToString()} has another time but the same content: not converted")
                        return@locked Kept(record.files.map { File(dir, it) }, false)
                    }
                    is ConvertedHome.Staleness.Changed -> {
                        folders.logChange("changed  $where: ${state.reasons.joinToString("; ")}; converted again")
                        say("${source.name}: $where is converted again: ${state.reasons.joinToString("; ")}")
                    }
                }
            }
            val stamps = ConvertedHome.stamps(base, sourceFiles)
            val staging = File(dir, ".converting-${model.nameWithoutExtension}")
            staging.deleteTree()
            staging.mkdirs()
            val started = System.nanoTime()
            val made = when (target) {
                ModelFile.PTE -> "pte + ptd"
                ModelFile.COREML, ModelFile.AOTI -> target.word
                ModelFile.PROGRAM -> null
                ModelFile.ONNX, ModelFile.TORCHSCRIPT -> throw refusal(source, target)
            }
            // Through an ExportedProgram, but for AOTI4onnx, which compiles an ONNX in one step
            val through = source.format != ModelFile.PROGRAM && !(source.format == ModelFile.ONNX && target == ModelFile.AOTI)
            val route = listOfNotNull(source.format.word, "pt2".takeIf { through }, made).joinToString(" -> ")
            val produced: List<File> = try {
                val out = File(staging, fileName).toPath()
                val steps = listOfNotNull("export ${source.format.word} -> pt2".takeIf { through }, made?.let { (if (target == ModelFile.PTE) "lower " else "compile ") + (if (through) "pt2" else source.format.word) + " -> $it" })
                converting(source, route, say) { p -> TaskProgress.track("converting ${source.name}", steps) { step ->
                    // The export first on its own, so it is said as a step; the step after finds it in modelrt's cache
                    if (steps.size == 2) {
                        step(0)
                        p.programFrom(source.file.toPath(), options.shapes, options.dtype)
                    }
                    step(steps.size - 1)
                    when (target) {
                        ModelFile.PTE -> p.writePte(source.file.toPath(), out, options.shapes, options.backend, options.dtype).let { pte ->
                            // The .pte, its weights, and the names of its inputs (a .pte has none of its own)
                            listOf(pte.pte.toFile()) + pte.ptd.map(Path::toFile) +
                                listOfNotNull(File(staging, fileName.substringBeforeLast('.') + ".meta.json").takeIf { it.isFile })
                        }
                        ModelFile.COREML -> listOf(p.writeMlpackage(source.file.toPath(), out, options.shapes).toFile())
                        ModelFile.AOTI -> listOf(p.writeAoti(source.file.toPath(), out, options.shapes, options.dtype).toFile())
                        ModelFile.PROGRAM -> listOf(p.writeProgram(source.file.toPath(), out, options.shapes, options.dtype).toFile())
                        ModelFile.ONNX, ModelFile.TORCHSCRIPT -> throw refusal(source, target)
                    }
                } }
            } catch (e: Throwable) {
                staging.deleteTree()
                // A first conversion that failed leaves no empty folder behind
                if (dir.list()?.isEmpty() == true) dir.delete()
                throw e
            }
            val seconds = (System.nanoTime() - started) / 1e9
            val files = ConvertedHome.moveInto(staging, dir, produced.map { it.name })
            ConvertedHome.write(model, ConvertedHome.Record(
                target.word, files.map { it.name }, source.file.absolutePath, stamps, asked, route, ConvertedHome.now(), Math.round(seconds * 10) / 10.0,
            ))
            carrySideFiles(source, dir)
            folders.logChange("converted ${shown(source.file)} -> $where ($route; $asked) in ${"%.1f".format(seconds)} s" + if (record != null) ", in place of the one before" else "")
            Kept(files, true)
        }

    /**
     * Removes a converted model: [files], its record, and its folder when only the side files carried into it are left.
     * Logged in AMP/models/changes.log with [why]
     */
    fun discard(files: List<File>, why: String) {
        val model = files.firstOrNull() ?: return
        val dir = model.absoluteFile.parentFile
        files.forEach { it.deleteTree() }
        ConvertedHome.recordFile(model).delete()
        BoundedPrograms.forgetOld(model)
        val left = dir.listFiles().orEmpty().filter { !it.name.startsWith(".") }
        if (left.all { it.isFile && it.name in SIDE_FILES }) dir.deleteTree()
        ModelFolders.amp.logChange("removed  ${shown(model)}: $why")
    }

    /** The files of [source] a conversion reads, relative to its folder: the file itself, and an ONNX's external data */
    private fun sourceFilesOf(source: ModelSource): List<String> {
        val base = source.file.absoluteFile.parentFile
        val external = if (source.format == ModelFile.ONNX) runCatching { pipeline.digest(source.file.toPath()).externalFiles }.getOrDefault(emptyList()) else emptyList()
        return (listOf(source.file.name) + external).distinct().filter { File(base, it).isFile }
    }

    /** A model put somewhere by hand: its file, and a .pte's .ptd and .meta.json beside it */
    private fun filesOf(model: File, target: ModelFile): List<File> = listOf(model) +
        if (target == ModelFile.PTE) ExecuTorchRuntime.weightsOf(model.toPath()).map(Path::toFile) + listOf(model.resolveSibling(model.nameWithoutExtension + ".meta.json")).filter { it.isFile } else emptyList()

    /** [file] as the log says it: `AMP/models/ptdPte/x/x.pte` inside AMP, its path outside */
    internal fun shown(file: File): String {
        val amp = ModelFolders.amp.amp.absoluteFile
        return if (file.absoluteFile.startsWith(amp)) "AMP/" + file.absoluteFile.relativeTo(amp).invariantSeparatorsPath else file.path
    }

    /** [step] on the pipeline, its failure said with the model's name; [say] hears whether it converted or found it cached */
    private fun <T> converting(source: ModelSource, route: String, say: (String) -> Unit, step: (ModelPipeline) -> T): T {
        val pipeline = pipeline
        val before = pipeline.conversionsRun
        val started = System.nanoTime()
        val result = try {
            step(pipeline)
        } catch (e: ConversionException) {
            throw IllegalStateException("converting ${source.name} ($route) failed: ${e.message}", e)
        }
        val ran = pipeline.conversionsRun - before
        say("${source.name}: $route converted ($ran step${if (ran == 1) "" else "s"}) in ${(System.nanoTime() - started) / 1_000_000} ms")
        return result
    }

    /**
     * [what] converted [to] a [vektor.convert], kept in `AMP/models/<type>/<name>` ([kept]: converted only when
     * its source changed), or written to [output] (a file, or a folder to write `<name>.<ext>` in), with the model's
     * config and tokenizer beside it. It is checked before it is returned: a .pte, an .mlpackage and an AOTInductor
     * package are loaded on their runtime and must answer as their source does; an ExportedProgram, which no runtime
     * runs, must be there and not empty. What fails its check is deleted, with its record, and refused
     */
    fun convert(what: String, to: vektor.convert, output: File? = null, options: OptimOptions = OptimOptions(), say: (String) -> Unit = {}): ConvertedModel {
        val target = to.file
        GgufPrograms.find(what)?.let { gguf ->
            require(options.copy(sequenceLength = OptimOptions().sequenceLength) == OptimOptions()) { "convertModel(\"$what\", convert.$to): a GGUF takes no inputShape, backend or dtype" }
            // Its own default is another model's 128 tokens, which nobody means for a text model
            val tokens = options.sequenceLength.toInt().takeIf { it != OptimOptions().sequenceLength.toInt() }
            return GgufPrograms.convert(gguf, target, output, tokens, say)
        }
        val source = source(what, "convertModel")
        @Suppress("NAME_SHADOWING") val options = ofText(source, options)
        if (source.format !in setOf(ModelFile.ONNX, ModelFile.PROGRAM, ModelFile.TORCHSCRIPT) || source.format == target) throw refusal(source, target)
        val out = outputFile(source, target, output, options)
        // Refused before anything converts: what the digest rules out, and what can't run here (it can't be checked)
        val route = plan(source, options).route(target.target!!)
        if (route is Route.Closed) throw IllegalStateException("convertModel(\"$what\", convert.$to): ${source.name} can't become ${target.label}: ${route.reasons.joinToString("; ")}")
        val kept = kept(source, target, options, out.absoluteFile.parentFile, say, out.name)
        val files = kept.files
        val checks = ArrayList<String>()
        files.forEach { requireWritten(it, source, target) }
        checks += (if (kept.converted) "wrote " else "kept, not converted: ") + files.joinToString { "${it.name} (${sizeOf(it) / 1024} KB)" }
        if (target != ModelFile.PROGRAM) {
            val reason = try {
                val model = if (target == ModelFile.PTE) pipeline.loadPte(files.first().toPath(), ptdOf(files)) else load(files.first())
                model.use { verify(source, it, options, checks) }
            } catch (e: Exception) {
                "${target.label} could not be loaded: ${e.message}"
            }
            if (reason != null) {
                discard(files, "it failed its check, $reason")
                throw IllegalStateException("convertModel(\"$what\", convert.$to): the converted model is wrong, $reason; nothing was kept")
            }
        } else {
            checks += "an ExportedProgram runs on no runtime here; initModelOptimized(File(\"${out.path}\")) converts it on to a .pte and checks that"
        }
        val beside = carrySideFiles(source, out.absoluteFile.parentFile)
        if (beside.isNotEmpty()) checks += "with its ${beside.joinToString { it.name }} beside it"
        checks.forEach { say("${source.name}: $it") }
        return ConvertedModel(files.first(), target, files, checks)
    }

    /** [options] for a decoder nobody gave a length: 512 tokens, as for a GGUF, not the 128 of a model that reads one text */
    private fun ofText(source: ModelSource, options: OptimOptions): OptimOptions =
        if (source.format != ModelFile.ONNX || options.sequenceLength != OptimOptions().sequenceLength ||
            runCatching { pipeline.digest(source.file.toPath()).cache }.getOrDefault(emptyList()).isEmpty()) options
        else options.copy(sequenceLength = GgufPrograms.PLAIN_TOKENS.toLong())

    private fun refusal(source: ModelSource, target: ModelFile) = IllegalArgumentException(
        "convertModel: ${source.name} is ${source.format.label}, which can't become ${target.label}; " + when (source.format) {
            ModelFile.PTE, ModelFile.COREML, ModelFile.AOTI -> "it is compiled, nothing converts out of it: convert from what it was made of"
            ModelFile.PROGRAM -> "it is one already"
            ModelFile.ONNX, ModelFile.TORCHSCRIPT -> "convertModel writes ${ModelFile.targets.joinToString { it.word }}"
        })

    /** What a model reads beside its file: its labels, tokenizer and preprocessor; a converted model opened by its path needs them too */
    val SIDE_FILES = listOf(
        "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "merges.txt",
        "preprocessor_config.json", "generation_config.json", "modules.json", "1_Pooling/config.json",
    )

    /** The [SIDE_FILES] of [source] (the nearest of its homes that has each) copied into [dir] where it has none of its own */
    private fun carrySideFiles(source: ModelSource, dir: File): List<File> = SIDE_FILES.mapNotNull { name ->
        val there = File(dir, name)
        val from = source.homes.map { File(it, name) }.firstOrNull { it.isFile } ?: return@mapNotNull null
        if (there.exists() || from.canonicalPath == there.canonicalPath) return@mapNotNull null
        copy(from, there)
    }

    /** Where convertModel writes: [output] as a file with the target's extension, or a folder for `<name>.<ext>` */
    private fun outputFile(source: ModelSource, target: ModelFile, output: File?, options: OptimOptions): File {
        val fileName = fileNameOf(source, target, options)
        if (output == null) return File(homeOf(source, target), fileName)
        val given = ImportedModels.expand(output.path)
        val isFile = given.extension.equals(target.extension, ignoreCase = true)
        if (!isFile && given.extension.isNotEmpty() && !given.isDirectory) throw IllegalArgumentException(
            "convertModel: ${given.name} is no .${target.extension} file; give one, or a folder to write $fileName in")
        val file = if (isFile) given else File(given, fileName)
        require(file.canonicalPath != source.file.canonicalPath) { "convertModel: ${file.path} is the model it converts from" }
        return file
    }

    /** [from], a file or a folder (an .mlpackage), copied to [to] in place of what is there */
    private fun copy(from: File, to: File): File {
        to.absoluteFile.parentFile.mkdirs()
        if (from.isDirectory) {
            to.deleteTree()
            from.copyRecursively(to, overwrite = true)
        } else {
            Files.copy(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
        return to
    }

    private fun sizeOf(file: File): Long = if (file.isDirectory) file.treeFiles().sumOf { it.length() } else file.length()

    private fun requireWritten(file: File, source: ModelSource, target: ModelFile) =
        check(file.exists() && sizeOf(file) > 0) { "converting ${source.name} to ${target.label} wrote nothing at ${file.path}" }

    // ---- Checking a conversion ----

    /**
     * Whether [model], a compiled form of [source], answers as its source does: AmieConversion's check, the same inputs
     * to both (made by its rules from the digest) and every output compared, against ONNX Runtime for ONNX and PyTorch
     * for an ExportedProgram, within the tolerance its rules give the runtime and dtype. What was compared is written to
     * [steps]; null when it passed, else the reason
     */
    fun verify(source: ModelSource, model: RuntimeModel, options: OptimOptions?, steps: MutableList<String>): String? {
        val o = options ?: OptimOptions()
        // A compiled model only has to run; a source is read by the converters
        val from = if (source.format in listOf(ModelFile.PTE, ModelFile.COREML, ModelFile.AOTI)) runners else pipeline
        val check = from.verify(source.file.toPath(), model, o.shapes, o.dtype)
        steps += check.steps
        return check.reason
    }
}
