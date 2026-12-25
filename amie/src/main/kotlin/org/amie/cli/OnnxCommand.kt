package org.amie.cli

import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.conversion.GraphViewer
import org.example.project.components.terminal.conversion.OnnxMerges
import modelrt.python.PythonCallException
import java.io.File

/** `amie onnx`: a model's graph in the browser, and several graphs merged into one */
object OnnxCommand : Command("onnx", "ONNX graphs: shown in the browser with Netron, and several merged into one model") {
    override val actions = listOf(
        "onnx view <model|file.onnx> [--port 8080] [--no-open]" to "shows the graph at http://localhost:8080, or a free port when that is taken, until ctrl-c; a model by its name in AMP, or a file. Only this machine can open it. Netron is downloaded the first time",
        "onnx merge <a> <b> [more] -o merged.onnx [--map out=in,out2=in2]" to "joins the graphs one after another: the outputs of each feed the inputs of the next, by their names or by what fits, or as --map says. Only what initModOptim runs on ExecuTorch is merged: each model is tried first, then the result, which takes minutes; when one fails nothing is written. merged.json says what was merged, each model under a key of its own",
        "onnx merge <a> <b> [more] -o merged.onnx --parallel [--share-inputs]" to "puts the graphs side by side in one model; --share-inputs feeds inputs of the same name once",
        "onnx merge ... --force --view" to "--force writes over merged.onnx and merged.json, --view shows the result",
    )
    override val valued = setOf("--port", "-o", "--map")
    private val switches = setOf("--no-open", "--parallel", "--share-inputs", "--force", "--view")

    override fun run(args: List<String>, options: Options): Int {
        args.firstOrNull { it.startsWith("--") && '=' !in it && it !in valued && it !in switches && it != "--help" }?.let { return failUsage("Unknown option $it for onnx") }
        return super.run(args, options)
    }

    override fun perform(action: String, flags: Flags, options: Options): Int? = when (action) {
        "view" -> {
            val name = flags.requireWord(0, "the model's name or its .onnx file") ?: return Amie.EXIT_USAGE
            if (flags.words.size > 1) return failUsage("view shows one model; merge joins several")
            val port = flags.valueOf("--port")?.let { p -> p.toIntOrNull()?.takeIf { it in 1..65535 } ?: return failUsage("--port needs a number from 1 to 65535") }
            view(modelFile(name), port, open = !flags.has("--no-open"))
        }
        "merge" -> merge(flags)
        else -> null
    }

    private fun view(model: File, port: Int?, open: Boolean): Int {
        if (!File(GraphViewer.home, "index.html").isFile) println("Downloading Netron ${GraphViewer.VERSION}, which draws the graph (4 MB, once)")
        GraphViewer.open(model, port).use { viewer ->
            println("${model.name} is at ${viewer.url} until ctrl-c")
            if (open) LearnBook.openInBrowser(viewer.url)
            Thread.currentThread().join()
        }
        return Amie.EXIT_OK
    }

    private fun merge(flags: Flags): Int {
        if (flags.words.size < 2) return failUsage("merge takes two models or more")
        val output = File(flags.valueOf("-o") ?: return failUsage("Where does the merged model go? -o merged.onnx")).absoluteFile
        if (output.extension != "onnx") return failUsage("-o is a file ending in .onnx")
        val connect = connections(flags.valueOf("--map")) ?: return failUsage("--map is output=input, more of them after commas")
        val models = flags.words.map { OnnxMerges.Part(it, modelFile(it)) }
        val how = OnnxMerges.How(connect, flags.has("--parallel"), flags.has("--share-inputs"), flags.has("--force"))
        val done = try {
            OnnxMerges.merge(models, output, how, say = ::println)
        } catch (e: PythonCallException) {
            return fail("Not merged: ${e.pythonMessage}")
        } catch (e: OnnxMerges.Refused) {
            return fail(e.message!!)
        }
        done.merged.connected.forEach { println("  $it") }
        println("${done.model.path}: ${done.merged.nodes} operators, runs on ExecuTorch with initModOptim")
        println("  inputs   ${done.merged.inputs.joinToString(", ")}")
        println("  outputs  ${done.merged.outputs.joinToString(", ")}")
        println("  record   ${done.record.path}: ${done.merged.models.keys.joinToString(", ")}")
        return if (flags.has("--view")) view(output, null, open = !flags.has("--no-open")) else Amie.EXIT_OK
    }

    /** `a=b,c=d` as pairs; null when it isn't that */
    internal fun connections(text: String?): List<Pair<String, String>>? = text.orEmpty().split(',').filter { it.isNotBlank() }.map { pair ->
        val (out, into) = pair.split('=').map { it.trim() }.takeIf { it.size == 2 && it.none(String::isEmpty) } ?: return null
        out to into
    }

    /** The file [name] is, or the ONNX file of AMP's model of that name; of several, the error lists them */
    private fun modelFile(name: String): File {
        File(name).takeIf { it.isFile }?.let { return it.absoluteFile }
        val dir = File(name).takeIf { it.isDirectory } ?: ModelFolders.amp.modelDir(name)
            ?: throw IllegalArgumentException("No file and no model '$name'; amie model list names the models")
        val files = dir.walkTopDown().filter { it.isFile && it.extension == "onnx" }.sorted().toList()
        return when (files.size) {
            0 -> throw IllegalArgumentException("'$name' has no .onnx file in ${dir.path}")
            1 -> files.single().absoluteFile
            else -> throw IllegalArgumentException("'$name' has several graphs, give one of them:\n" + files.joinToString("\n") { "  ${it.path}" })
        }
    }
}
