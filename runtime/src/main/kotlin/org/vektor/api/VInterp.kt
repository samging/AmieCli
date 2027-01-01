package org.vektor.api

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import org.example.project.amp.AmpFolder
import vektor.InteractionModel
import org.example.project.components.terminal.window.controller.ResponseDto
import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_ENV
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.huggingFace.HfImports
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.runtime.ScriptRuns
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.script.SandboxLogger
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import java.io.File
import java.util.function.Consumer

/**
 * A block of a program that asks vektor, for Java: it is given the interpreter's whole API, the [ScriptLogger] a
 * main.kts calls (initModel, initModelOptimized, initModelBounded, sessionMod, group, importFromHuggingFace, ortClosable, modelBuilder, serve, ...)
 */
fun interface VektorBlock<T> {
    @Throws(Exception::class)
    fun run(vektor: ScriptLogger): T
}

/**
 * Vektor from Java, or any JVM language, without a script: the models of an AMP folder opened as a script's initModel and
 * initModelOptimized open them (checked on their first open, refused while they fail), and a Hub repo imported into it. A
 * model is an [InteractionModel], AutoCloseable: `predict(text)`, `scores(text)`, `run(text)`, `run(feeds)`, `inputs`.
 *
 * The whole API of a script is the block of [vektor.withInterpreter], as the interpreter runs a main.kts: one run, `library:<name>` among the
 * runs, in the env asked for, and what it opened closed when it ends, as an ortClosable block's is. [script] is the
 * same API with nothing managed.
 *
 * A program carries it as it does any library: Gradle's installDist, distZip or a fat jar take its jars along, and it runs where no
 * vektor is installed. It is built against the install's Maven repository (`vektor lib repo`) or its jars (`vektor lib`), whose
 * version it then has. From its first use the process answers the
 * interpreter on a socket of its own (LiveSessions): `vektor session list` shows its sessions while it runs, and
 * `vektor session terminate <pid>#<id>` closes one in it.
 *
 * ```java
 * import static vektor.vektor.*;
 *
 * import vektor.InteractionModel;
 *
 * useAmp(new File("/path/to/AMP"));       // optional, before anything else: the app's AMP folder otherwise
 * String name = importFromHuggingFace("Xenova/distilbert-base-uncased-finetuned-sst-2-english", "sst2");
 * try (InteractionModel m = initModel(name)) {
 *     System.out.println(m.predict("I love it"));   // POSITIVE
 * }
 * String label = withInterpreter(api -> initModel("sst2").predict("I love it"));
 * ```
 */
object VInterp {
    @Volatile private var settled: File? = null
    @Volatile private var live = false

    private val script: ScriptLogger by lazy {
        amp()
        SandboxLogger(ScriptEnvironments.open(DEFAULT_ENV), null, CoroutineScope(Dispatchers.IO))
    }

    /** Uses [folder] as the AMP folder. Only before the first [amp], [initModel], [openModel] or [importFromHuggingFace]: one per process */
    @JvmStatic
    @Synchronized
    fun useAmp(folder: File) {
        settled?.let { check(it.absoluteFile == folder.absoluteFile) { "the AMP folder is already $it: useAmp goes before anything else" } }
        settled = AmpFolder.resolve(folder.path)
    }

    /** The AMP folder in use: the one [useAmp] gave, else VEKTOR_AMP_DIR, else the app's (as the Vektor interpreter's) */
    @JvmStatic
    @Synchronized
    fun amp(): File {
        val folder = settled ?: AmpFolder.resolve(null).also { settled = it }
        if (!live) {
            live = true
            LiveSessions.start("library ${System.getProperty("sun.java.command").orEmpty().substringBefore(' ').ifEmpty { "program" }}")
        }
        return folder
    }

    /**
     * Where the install is that these classes came from: the folder with bin/vektor, whose lib/ (`vektor lib`) or repo/
     * (`vektor lib repo`, the Maven repository a Gradle build names) they are in; null outside an install
     */
    @JvmStatic
    fun home(): File? = runCatching { File(VInterp::class.java.protectionDomain.codeSource.location.toURI()) }.getOrNull()?.let(::installOf)

    /** The install [jar] is in the lib/ or repo/ of, or null */
    internal fun installOf(jar: File): File? {
        if (!jar.isFile) return null
        // repo/org/vektor/vektor-runtime/<version>/<jar> is the deepest place
        return generateSequence(jar.parentFile) { it.parentFile }.take(5).firstOrNull { it.name == "lib" || it.name == "repo" }
            ?.parentFile?.takeIf { home -> File(home, "bin/vektor").isFile }
    }

    /** The model [name] names (in AMP/models, or an ONNX, .pt2 or .pte file by its path) as a script's initModel opens it: tested the first time, then marked as checked */
    @JvmStatic
    fun initModel(name: String): InteractionModel = script.initModel(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModel(model: File): InteractionModel = script.initModel(model)

    /** The same without the tests: only a model marked as checked, any other is refused. A script's openModel */
    @JvmStatic
    fun openModel(name: String): InteractionModel = script.openModel(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun openModel(model: File): InteractionModel = script.openModel(model)

    /** The model with no check at all, neither the tests nor the mark: for one you know is fine. A script's initModelForce */
    @JvmStatic
    fun initModelForce(name: String): InteractionModel = script.initModelForce(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModelForce(model: File): InteractionModel = script.initModelForce(model)

    /** [initModelOptimized] with no check at all. A script's initModelOptimizedForce */
    @JvmStatic
    fun initModelOptimizedForce(name: String): InteractionModel = script.initModelOptimizedForce(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModelOptimizedForce(model: File): InteractionModel = script.initModelOptimizedForce(model)

    /** The model [name] names on ExecuTorch when it converts (kept converted), else on ONNX Runtime: a script's initModelOptimized */
    @JvmStatic
    fun initModelOptimized(name: String): InteractionModel = script.initModelOptimized(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModelOptimized(model: File): InteractionModel = script.initModelOptimized(model)

    /** [initModelOptimized] with the program's weights mapped from a file, not in memory; refused when they can't be. A script's initModelBounded */
    @JvmStatic
    fun initModelBounded(name: String): InteractionModel = script.initModelBounded(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModelBounded(model: File): InteractionModel = script.initModelBounded(model)

    /** What [initModelBounded] or [initModelOptimized] made of the model, opened bounded without the tests; refused when it isn't marked as checked */
    @JvmStatic
    fun openModelBounded(name: String): InteractionModel = script.openModelBounded(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun openModelBounded(model: File): InteractionModel = script.openModelBounded(model)

    /** [initModelBounded] with no check at all. A script's initModelBoundedForce */
    @JvmStatic
    fun initModelBoundedForce(name: String): InteractionModel = script.initModelBoundedForce(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun initModelBoundedForce(model: File): InteractionModel = script.initModelBoundedForce(model)

    /** What [initModelOptimized] made of the model, opened without the digest, the conversion and the tests; refused when it isn't marked as checked */
    @JvmStatic
    fun openModelOptimized(name: String): InteractionModel = script.openModelOptimized(name)

    /** The same for a model file or folder */
    @JvmStatic
    fun openModelOptimized(model: File): InteractionModel = script.openModelOptimized(model)

    /**
     * The Hugging Face [repo] (owner/name or its address) imported into AMP/models as [name] (blank: the repo's own),
     * its default files taken; nothing downloaded when it is there already. Answers the name to [initModel] it by
     */
    @JvmStatic
    fun importFromHuggingFace(repo: String, name: String): String {
        amp()
        return HfImports.ensure(repo, name)
    }

    /**
     * The models the JSON file [models] describes, each imported as the other [importFromHuggingFace] does; the names to [initModel] them by, in the file's
     * order: `{"models": [{"repo": "owner/name", "name": "mine"}, "owner/other"]}`. One that can't be had doesn't keep the
     * rest from coming in: the exception at the end names every one that is missing
     */
    @JvmStatic
    fun importFromHuggingFace(models: File): List<String> {
        amp()
        return HfImports.ensureAll(models)
    }

    /**
     * The interpreter's whole API, as a main.kts has it, with nothing managed: what it opens stays open until it is
     * closed or terminated, as at the prompt. [vektor.withInterpreter] is the managed way
     */
    @JvmStatic
    fun script(): ScriptLogger = script

    /** [block] with the whole API, in the default env: see the other [run] */
    @Deprecated(RUN)
    @JvmStatic
    @Throws(Exception::class)
    fun <T> run(name: String, block: VektorBlock<T>): T = within(InterpreterArguments(name = name)) { block.run(it) }

    /**
     * [block] with the interpreter's whole API, run as a main.kts is: one run, `library:<name>`, which owns what it
     * opens; the env [env] opened for it (its packages and groups, AMP/env/<env>), and the env in force before
     * put back after; what it opened (models, groups, packages, the templates and jobs it started in the background)
     * closed when it ends, however it ends, as an ortClosable block's is. What it answers must not be a model it
     * opened: that is closed by then. A run in another env than the default needs its own [ScriptLogger]
     */
    @Deprecated(RUN)
    @JvmStatic
    @Throws(Exception::class)
    fun <T> run(name: String, env: String, block: VektorBlock<T>): T = within(InterpreterArguments(name = name, env = env)) { block.run(it) }

    /**
     * The same for Kotlin, the API as the block's receiver: `VInterp.run("job") { initModel("sst2").predict(text) }`.
     * No defaults, so that Kotlin takes these over the [VektorBlock] ones, which it would for a call needing none
     */
    @Deprecated(RUN, ReplaceWith("withInterpreter(\"--name\", name, block = block)", "vektor.withInterpreter"))
    @JvmSynthetic
    @JvmName("runBlock")
    fun <T> run(name: String, block: ScriptLogger.() -> T): T = within(InterpreterArguments(name = name)) { it.block() }

    /** The same in the env [env] */
    @Deprecated(RUN, ReplaceWith("withInterpreter(\"--name\", name, \"--env\", env, block = block)", "vektor.withInterpreter"))
    @JvmSynthetic
    @JvmName("runBlockIn")
    fun <T> run(name: String, env: String, block: ScriptLogger.() -> T): T = within(InterpreterArguments(name = name, env = env)) { it.block() }

    private const val RUN = "withInterpreter runs the block, and takes the interpreter's options: import vektor.withInterpreter"

    /** [open] with the engine and the AMP folder of [arguments]: the work of [vektor.initModel] and the others that open a model */
    internal fun opening(arguments: InterpreterArguments, open: () -> InteractionModel): InteractionModel {
        arguments.amp?.let(::useAmp)
        return Engine.with(arguments.engine, open)
    }

    /** [body] as one run with [arguments]: [vektor.withInterpreter]'s work */
    internal fun <T> within(arguments: InterpreterArguments, body: (ScriptLogger) -> T): T {
        arguments.amp?.let(::useAmp)
        amp()
        val env = arguments.env
        val label = "library:${arguments.name.trim().ifEmpty { "library" }}"
        val before = ScriptEnvironments.current
        val logger = if (env == DEFAULT_ENV) script.also { ScriptEnvironments.open(DEFAULT_ENV) }
            else SandboxLogger(ScriptEnvironments.open(env), null, CoroutineScope(Dispatchers.IO))
        try {
            return Engine.with(arguments.engine) { ScriptRuns.trackAs(label) { OrtScopes.closable(label) { body(logger) } } }
        } finally {
            if (before != null && before.name != env) ScriptEnvironments.open(before.name)
        }
    }

    /**
     * Where the lines a script logs go (log, info, error, data, output, and the models' answers): [lines] takes each
     * one's text; null puts them back to AMP/logs.txt only, where they always go as well
     */
    @JvmStatic
    fun onLog(lines: Consumer<String>?) {
        headlessConsole = lines?.let { take -> { dto: ResponseDto -> dto.message?.let(take::accept) } }
    }

    /** The sessions open in this process, one line each, as `vektor session list` shows them: `#id  name  kind  scope` */
    @JvmStatic
    fun sessions(): List<String> = HeadlessVektor.listSessions().map { s ->
        listOf("#${s.id}", s.owner, s.kind, s.scope.orEmpty()).joinToString("  ").trimEnd()
    }

    /** Closes every session open of the model [what] (`terminate("sst2")`), or the one of a `#id` or a name as [sessions] shows it, or all for `all`; how many closed, as `vektor session terminate`. A model that is answering goes on and stays open: an IllegalStateException says so */
    @JvmStatic
    fun terminate(what: String): Int =
        if (what.equals("all", ignoreCase = true)) HeadlessVektor.terminateAll() else HeadlessVektor.terminate(what)
}
