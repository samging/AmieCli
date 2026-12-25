package org.amie.cli

import org.example.project.util.treeFiles
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.GraphViewer
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.conversion.OnnxMerges
import org.example.project.components.terminal.window.controller.console.LiveSessions
import modelrt.python.PythonCallException
import org.example.project.components.terminal.window.controller.util.bytes
import java.io.File

/** `amie onnx`: a model's graph in the browser, and several graphs merged into one */
object OnnxCommand : Command("onnx", "ONNX graphs: shown in the browser with Netron, and several merged into one model") {
    override val actions = listOf(
        "onnx view <model|file.onnx> [--port 8080] [--no-open]" to "shows the graph at http://localhost:8080, or a free port when that is taken, until ctrl-c (at the prompt, until amie is left or served stop closes it); a model by its name in AMP, a merged one by its name (group list), or a file. Only this machine can open it. Netron is downloaded the first time",
        "onnx merge <a> <b> [more] -o merged.onnx [--map out=in,out2=in2]" to "joins the graphs one after another: the outputs of each feed the inputs of the next, by their names or by what fits, or as --map says. Only what initModOptim runs on ExecuTorch is merged: each model is tried first, then the result, which takes minutes; when one fails nothing is written. merged.json says what was merged, each model under a key of its own, and the result is put among the models too, by the name of its file (with a number when that is taken), for model list, group list and initMod",
        "onnx merge <a> <b> [more] -o merged.onnx --parallel [--share-inputs]" to "puts the graphs side by side in one model; --share-inputs feeds inputs of the same name once",
        "onnx merge ... --force --view" to "--force writes over merged.onnx and merged.json, --view shows the result",
    )
    override val valued = setOf("--port", "-o", "--map")
    override val switches = setOf("--no-open", "--parallel", "--share-inputs", "--force", "--view")

    override fun perform(action: String, flags: Flags, options: Options): Int? = when (action) {
        "view" -> {
            val name = flags.requireWord(0, "the model's name or its .onnx file") ?: return Amie.EXIT_USAGE
            if (flags.words.size > 1) return failUsage("view shows one model; merge joins several")
            view(name, flags)
        }
        "merge" -> merge(flags)
        else -> null
    }

    /** The graph of [name], a file or a model of AMP, as --port and --no-open of [flags] say */
    internal fun view(name: String, flags: Flags): Int {
        val port = flags.valueOf("--port")?.let { p -> p.toIntOrNull()?.takeIf { it in 1..65535 } ?: return failUsage("--port needs a number from 1 to 65535") }
        val model = modelFile(name) ?: return Amie.EXIT_OK
        // One merged elsewhere, or by an amie that kept no list, is listed from now on
        MergedGraphs.remember(model)
        // A model of AMP by its name: its file is often just model.onnx
        return view(model, port, open = !flags.has("--no-open"), title = if (File(name).exists()) model.name else name)
    }

    private fun view(model: File, port: Int?, open: Boolean, title: String = model.name): Int {
        // At the prompt, where they stay open: the one shown already
        GraphViewer.all.firstOrNull { it.model == model && port == null }?.let {
            println("${it.name} is at ${it.url}")
            if (open) LearnBook.openInBrowser(it.url)
            return Amie.EXIT_OK
        }
        if (!File(GraphViewer.home, "index.html").isFile) println("Downloading Netron ${GraphViewer.VERSION}, which draws the graph (4 MB, once)")
        val viewer = GraphViewer.open(model, port, title = title)
        if (Repl.running) {
            println("${viewer.name} is at ${viewer.url} until amie is left; amie served stop ${viewer.name} closes it before")
            if (open) LearnBook.openInBrowser(viewer.url)
            return Amie.EXIT_OK
        }
        viewer.use {
            if (!LiveSessions.answering) LiveSessions.start("amie onnx view")
            println("${viewer.name} is at ${viewer.url} until ctrl-c")
            if (open) LearnBook.openInBrowser(viewer.url)
            viewer.awaitClose()
        }
        return Amie.EXIT_OK
    }

    private fun merge(flags: Flags): Int {
        if (flags.words.size < 2) return failUsage("merge takes two models or more")
        val output = File(flags.valueOf("-o") ?: return failUsage("Where does the merged model go? -o merged.onnx")).absoluteFile
        if (output.extension != "onnx") return failUsage("-o is a file ending in .onnx")
        val connect = connections(flags.valueOf("--map")) ?: return failUsage("--map is output=input, more of them after commas")
        val models = flags.words.map { OnnxMerges.Part(it, modelFile(it) ?: return Amie.EXIT_OK) }
        val how = OnnxMerges.How(connect, flags.has("--parallel"), flags.has("--share-inputs"), flags.has("--force"))
        val done = try {
            OnnxMerges.merge(models, output, how, say = ::println)
        } catch (e: PythonCallException) {
            return fail("Not merged: ${e.pythonMessage}")
        } catch (e: OnnxMerges.Refused) {
            return fail(e.message!!)
        }
        // Among the models too, where model list and initMod find it; merged as it is, a full disk only leaves it where it was put
        val kept = runCatching { MergedGraphs.keep(done.model, replace = flags.has("--force")) }.getOrElse { e ->
            System.err.println("The merged model could not be put among the models: ${e.message ?: e.javaClass.simpleName}")
            MergedGraphs.remember(done.model)
            null
        }
        done.merged.connected.forEach { println("  $it") }
        println("${done.model.path}: ${done.merged.nodes} operators, runs on ExecuTorch with initModOptim")
        println("  inputs   ${done.merged.inputs.joinToString(", ")}")
        println("  outputs  ${done.merged.outputs.joinToString(", ")}")
        println("  record   ${done.record.path}: ${done.merged.models.keys.joinToString(", ")}")
        kept?.let { println("  model    '${it.name}' in model list and group list; initMod(${it.name.quoted()}) opens it, group check ${it.name} checks it") }
        return if (flags.has("--view")) view(output, null, open = !flags.has("--no-open")) else Amie.EXIT_OK
    }

    /** `a=b,c=d` as pairs; null when it isn't that */
    internal fun connections(text: String?): List<Pair<String, String>>? = text.orEmpty().split(',').filter { it.isNotBlank() }.map { pair ->
        val (out, into) = pair.split('=').map { it.trim() }.takeIf { it.size == 2 && it.none(String::isEmpty) } ?: return null
        out to into
    }

    /** The ONNX files of the folder [dir], sorted */
    internal fun graphsIn(dir: File): List<File> = dir.treeFiles().filter { it.extension == "onnx" }.sorted().toList()

    /** The file [name] is, or the ONNX file of AMP's model of that name; of several, the one picked (null when the pick is left), or without a terminal an error that lists them */
    private fun modelFile(name: String): File? {
        File(name).takeIf { it.isFile }?.let { return it.absoluteFile }
        val dir = File(name).takeIf { it.isDirectory } ?: ModelFolders.amp.modelDir(name)
        val merged = if (dir == null) MergedGraphs.named(name).map { it.file } else emptyList()
        if (dir == null && merged.isEmpty()) throw IllegalArgumentException("No file and no model '$name'; amie model list names the models, amie group list the merged ones")
        val files = dir?.let(::graphsIn) ?: merged
        return when (files.size) {
            0 -> throw IllegalArgumentException("'$name' has no .onnx file in ${dir?.path}, and the graph is drawn from one")
            1 -> files.single().absoluteFile
            else -> if (Picker.possible) Picker.pick(
                "'$name' has several graphs", files.mapIndexed { i, f -> Picker.Line.Row(i, "${dir?.let(f::relativeTo) ?: f}  ${bytes(f.length())}") }, taken = setOf(0), several = false,
                status = { rows -> rows.firstOrNull()?.let { files[it].path }.orEmpty() }, enter = "takes the one under the cursor",
            )?.firstOrNull()?.let { files[it].absoluteFile } else throw IllegalArgumentException("'$name' has several graphs, give one of them:\n" + files.joinToString("\n") { "  ${it.path}" })
        }
    }
}
