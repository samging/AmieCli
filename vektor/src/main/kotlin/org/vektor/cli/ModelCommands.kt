/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

import org.example.project.util.deleteTree
import org.example.project.util.treeFiles
import org.example.project.components.terminal.conversion.MergeChecks
import org.example.project.components.terminal.conversion.MergeDebug
import org.example.project.components.terminal.conversion.MergeRules
import org.example.project.components.terminal.conversion.MergeTemplate
import org.example.project.components.terminal.conversion.MergedGraphs
import org.example.project.components.terminal.conversion.OnnxMerges
import org.example.project.components.terminal.window.controller.modelLoaders.ModelChecks
import org.example.project.components.terminal.window.controller.huggingFace.HfSize
import org.example.project.components.terminal.window.controller.huggingFace.ImportedModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.EncoderDecoderModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormats
import org.example.project.components.terminal.window.controller.modelLoaders.imported.ImportedModels
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Resolution
import org.example.project.components.terminal.window.controller.modules.deleteModule
import org.example.project.components.terminal.window.controller.modules.hasModule
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import kotlinx.coroutines.runBlocking
import org.example.project.amp.AmpModelName
import org.example.project.amp.ModelFolders
import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_ENV
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.huggingFace.HfException
import org.example.project.components.terminal.window.controller.huggingFace.HfImports
import org.example.project.components.terminal.window.controller.huggingFace.HfMenu
import org.example.project.components.terminal.window.controller.huggingFace.HfPick
import org.example.project.components.terminal.window.controller.util.bytes
import org.example.project.components.terminal.window.controller.huggingFace.HfSearchFormat
import org.example.project.components.terminal.window.controller.huggingFace.HfSearchKind
import org.example.project.components.terminal.window.controller.huggingFace.ImportedList
import org.example.project.components.terminal.window.controller.huggingFace.ModelOrigins
import org.example.project.components.terminal.window.controller.modules.MetricsReport
import org.example.project.components.terminal.window.controller.modules.ModelGroups
import org.example.project.components.terminal.window.controller.modules.ModuleManifest
import org.example.project.components.terminal.window.controller.modules.moduleExists
import org.example.project.components.terminal.window.controller.modules.modulesDir
import org.example.project.components.terminal.window.controller.modules.readRegistry
import org.example.project.components.terminal.window.controller.modules.readStoredManifest
import org.example.project.components.terminal.window.controller.pluginEngine.GitHubJars
import org.example.project.components.terminal.window.controller.pluginEngine.JarPackages
import org.example.project.components.terminal.window.controller.pluginEngine.PackageConfigFiles
import org.example.project.components.terminal.window.controller.pluginEngine.PackageMetadata
import org.example.project.components.terminal.window.controller.runtime.ModelServer
import org.example.project.components.terminal.window.controller.runtime.TextModels
import org.example.project.components.terminal.window.controller.runtime.readServing
import java.io.File

/** A string as a script writes it, so a name or a path can be put into generated script code */
internal fun String.quoted(): String = "\"" + replace("\\", "\\\\").replace("\"", "\\\"").replace("$", "\\$") + "\""

/** The first labels of a model and how many there are, for a list's row */
internal fun labelsCell(labels: List<String>, shown: Int = 6): String =
    if (labels.size <= shown + 2) labels.joinToString(", ") else labels.take(shown).joinToString(", ") + ", … (${labels.size} labels)"

object ModelsCommand : Command("model", "Your models") {
    override val actions = listOf(
        "model list" to "every model",
        "model check <name>" to "checks that it opens and answers",
        "model build <data.csv> [--name <name>] [--test <test.csv>]" to "trains an intent model on labeled rows",
        "model validate <name>" to "its last validation",
        "model serve <name> [--port <n>] [--host <h>] [--path <p>]" to "serves it over HTTP",
        "model metric <name> [--last] [--file]" to "its metrics, one entry per build",
        "model info <name>" to "labels, encoder, version, training",
        "model graph <name> [--port 8080] [--no-open]" to "its ONNX graph, in the browser",
        "model remove <name>" to "deletes it from AMP/models",
    )
    override val valued = setOf("--name", "--test", "--port", "--host", "--path")
    override val switches = setOf("--last", "--file", "--no-open")

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                // The labels shortened, so a model with forty of them doesn't push every column off the screen; model info names
                // them all. The managed file last: the one initModel opens, or the folder of a model that is a folder of files
                val rows = models().map { listOf(it.name, it.kind, it.version, it.origin, labelsCell(it.labels), it.check, it.file.shown) }
                if (rows.isEmpty()) println("No models in ${ModelFolders.amp.root.shown}") else printTable(listOf("Name", "Kind", "Version", "From", "Labels", "Check", "File"), rows)
                Vektor.EXIT_OK
            }
            "check" -> {
                val name = flags.requireWord(0, "the model's name, or a model file's path") ?: return Vektor.EXIT_USAGE
                val target = ModelChecks.targetOf(name) ?: return fail("$name is a package jar: packages are code, not models, and are not checked")
                if (target.files == null) return fail("No model '$name' in ${ModelFolders.amp.root.shown}; model list names them")
                ModelChecks.forget(target)
                val given = if (runCatching { ModelChecks.nameOnly(name, "initModel") }.isSuccess) name.quoted() else "File(${name.quoted()})"
                val code = "initModel($given).close()\n"
                Output.withInternalShown { ScriptRun.runCode(code, options.env, "check") }
                val record = ModelChecks.recordOf(target)
                when {
                    record == null -> fail("'$name' did not open, so it was not checked; the lines above say why")
                    record.passed -> { println("'$name' passed its check in ${record.millis} ms: ${record.steps.joinToString("; ")}"); Vektor.EXIT_OK }
                    else -> fail("'$name' failed its check: ${record.reason}. initModel refuses it until its files change")
                }
            }
            "remove" -> {
                val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                val folders = ModelFolders.amp
                // What goes, by kind, the folder named for the message
                val (kind, dir) = when {
                    hasModule(name) -> "intent" to (readRegistry().modules[name]?.let { File(modulesDir, it) } ?: File(modulesDir, name))
                    TextModels.has(name) -> "text" to TextModels.folder(name)
                    ImportedModels.has(name) -> "imported" to folders.typedDir(name)!!
                    else -> return fail("No model '$name' in ${folders.root.shown}; model list names them")
                }
                HeadlessVektor.terminate(name)
                ModelServer.stop(name, persist = false) // nothing written about a model that is going; deleteModule stops an intent model's serving itself
                val gone = when (kind) {
                    "intent" -> deleteModule(name)
                    "imported" -> ImportedList.delete(folders, name)
                    else -> dir.deleteTree()
                }
                if (!gone) return fail("'$name' could not be removed entirely; what is left is in ${dir.shown}")
                if (kind == "imported") println("model '$name' removed, with what was converted from it: ${ImportedList.lastDeleted.joinToString { it.shown }} gone")
                else println("$kind model '$name' removed: ${dir.shown} is gone")
                Vektor.EXIT_OK
            }
            "build" -> {
                val data = flags.requireWord(0, "the data file, a csv with a text and a label column") ?: return Vektor.EXIT_USAGE
                val file = File(data)
                if (!file.isFile) return fail("No file $data")
                val name = flags.valueOf("--name") ?: file.nameWithoutExtension
                val test = flags.valueOf("--test")
                val code = buildString {
                    append("val data = readFile(File(${file.absolutePath.quoted()}))\n")
                    if (test != null) append("relate(data, File(${File(test).absolutePath.quoted()}))\n")
                    append("modelBuilder(${name.quoted()}, data)\n")
                }
                Output.withInternalShown { ScriptRun.runCode(code, options.env, "build") }
            }
            "metric" -> {
                val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                if (!moduleExists(name)) return fail("No built model '$name'; model list names them")
                val file = java.io.File(org.example.project.components.terminal.window.controller.modules.moduleDir(name), "metrics.json")
                if (flags.has("--file")) { println(file.path); return Vektor.EXIT_OK }
                if (!file.isFile) return fail("'$name' has no metrics.json yet: it is written when the model is built")
                if (!flags.has("--last")) { println(file.readText().trimEnd()); return Vektor.EXIT_OK }
                val json = kotlinx.serialization.json.Json { prettyPrint = true }
                val runs = (json.parseToJsonElement(file.readText()) as? kotlinx.serialization.json.JsonObject)?.get("runs") as? kotlinx.serialization.json.JsonArray
                val last = runs?.lastOrNull() ?: return fail("${file.path} holds no build yet")
                println(json.encodeToString(kotlinx.serialization.json.JsonElement.serializer(), last))
                Vektor.EXIT_OK
            }
            "validate" -> {
                val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                if (!moduleExists(name)) return fail("No built model '$name'; model list names them")
                Output.withInternalShown { MetricsReport.load(name).print() }
                Vektor.EXIT_OK
            }
            "serve" -> {
                val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                if (!moduleExists(name)) return fail("No built model '$name'; model list names them")
                val port = flags.valueOf("--port")?.let { it.toIntOrNull() ?: return failUsage("--port needs a number") }
                val settings = readServing(name).with(port, flags.valueOf("--host"), flags.valueOf("--path"), null, null, null)
                val started = Output.withInternalShown { ModelServer.start(name, settings) }
                if (!started) return fail("'$name' could not start serving")
                println("'$name' answers ${settings.methods.joinToString("/")} at ${settings.url(name)}")
                Serving.waitWhileListening("vektor model serve $name")
                Vektor.EXIT_OK
            }
            "graph" -> OnnxCommand.view(flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE, flags)
            "info" -> {
                val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                val m = builtModels().firstOrNull { it.first == name }?.second
                when {
                    m != null -> printInfo(name, m)
                    TextModels.has(name) -> println("$name: a text model of ${TextModels.folder(name).shown}; initModel(\"$name\").answer(text) asks it")
                    else -> ImportedList.list(ModelFolders.amp).firstOrNull { it.name.equals(name, ignoreCase = true) }?.let { i -> printImported(i) }
                        ?: return fail("No model '$name'; model list names them")
                }
                Vektor.EXIT_OK
            }
            else -> null
        }
    }

    /**
     * An imported model as its folder holds it: where it came from, its model files by role (an encoder and decoder pair
     * named part by part), the files beside them, its tokenizer, the tokens its config names, its labels, and what
     * initModel gives for it
     */
    private fun printImported(i: ImportedModel) {
        println("${i.name}: imported${i.source?.let { " from ${it.repo} (${it.revision.take(8)}), ${it.downloadedAt.take(10)}" } ?: ""}")
        println("  format: ${i.format?.label ?: "unknown"}, ${bytes(i.bytes)} in ${i.dir.shown}")
        i.task?.let { println("  task: $it") }
        val scan = ModelFormats.scan(i.dir)
        fun shown(f: File) = "${f.relativeTo(i.dir).invariantSeparatorsPath} (${bytes(f.length())})"
        val pair = EncoderDecoderModel.of(scan)
        val models = scan.candidates.map { it.file }
        if (pair != null) {
            val (encoder, decoder, withPast) = pair
            println("  encoder: ${shown(encoder)}")
            println("  decoder: ${shown(decoder)}")
            withPast?.let { println("  decoder with past: ${shown(it)}") }
            val others = models - setOfNotNull(encoder, decoder, withPast)
            if (others.isNotEmpty()) println("  other model files: ${others.joinToString { shown(it) }}")
        } else if (models.isNotEmpty()) {
            println("  model: ${shown(models.first())}" + if (models.size > 1) "; also ${models.drop(1).joinToString { shown(it) }}" else "")
        }
        val companions = i.dir.treeFiles().filter { it !in models && it.name != ImportedList.SOURCE }.sortedBy { it.path }.toList()
        if (companions.isNotEmpty()) println("  with: ${companions.joinToString { shown(it) }}")
        val tokenizer = companions.firstOrNull { it.name == "tokenizer.json" }
        println("  tokenizer: " + (tokenizer?.let { "${it.relativeTo(i.dir).invariantSeparatorsPath}; text goes in as its ids" + if (pair != null) ", .tokens(text) and .text(ids) use it" else "" } ?: "none; the model takes tensors, or numbers read from the text"))
        val configs = listOf("generation_config.json", "config.json").mapNotNull { n -> companions.firstOrNull { it.name == n }?.readText() }
        fun token(vararg keys: String) = keys.firstNotNullOfOrNull { key -> configs.firstNotNullOfOrNull { Regex("\"$key\"\\s*:\\s*\\[?\\s*(\\d+)").find(it)?.groupValues?.get(1)?.let { v -> "$v ($key)" } } }
        val start = token("decoder_start_token_id", "bos_token_id")
        val end = token("eos_token_id")
        if (start != null || end != null) println("  tokens: " + listOfNotNull(start?.let { "start $it" }, end?.let { "end $it" }).joinToString(", "))
        if (i.labels.isNotEmpty()) println("  labels: ${i.labels.joinToString(", ")}")
        println("  initModel(\"${i.name}\"): " + when {
            pair != null -> "an encoder and decoder pair: .encoder and .decoder are its sessions (.decoderWithPast too when the file is there), .inputs names their tensors, .startToken and .endToken bound the decoding; a script wires the two (vektor docs, the pairs section)"
            i.labels.isNotEmpty() -> ".predict(text) the label, .scores(text) every label with its score, .inputs/.outputs/.run(…) the tensors"
            else -> ".inputs and .outputs name its tensors, .run(mapOf(…)) feeds them; .inference(text) when a tokenizer fills its inputs"
        })
    }

    /** A model of the AMP folder as the list has it: [version] is an import's format, [origin] the day a model was built or the repo it came from */
    data class Listed(val name: String, val kind: String, val version: String, val origin: String, val labels: List<String>, val check: String, val file: File)

    /** Every model of the AMP folder: the built ones, the text models, then the imported */
    fun models(): List<Listed> =
        builtModels().map { (name, m) -> Listed(name, "intent", m.version?.let { "v$it" } ?: "", m.createdAt.take(10), m.labels, checkCell(name), File(intentDir(name), m.model)) } +
            TextModels.names().map { Listed(it, "text", "", "", emptyList(), checkCell(it), TextModels.folder(it)) } +
            MergedGraphs.all().associateBy { it.name }.let { merges ->
                ImportedList.list(ModelFolders.amp).map {
                    val from = it.source?.repo ?: merges[it.name]?.let { m -> "merged from ${m.parts.joinToString(", ") { p -> p.key }}" } ?: ""
                    Listed(it.name, it.type, it.format?.label ?: "", from, it.labels, checkCell(it.name), importedFile(it))
                }
            }

    /** The built intent models by name, their manifests read as stored */
    /** The folder an intent model is kept in: the one the registry names, else its own name's */
    /** Whether the model passed its check for the files it has now: checked, failed, or blank when it wasn't checked since */
    private fun checkCell(name: String): String = ModelChecks.targetOf(name)?.let(ModelChecks::currentRecord)?.state ?: ""

    private fun intentDir(name: String): File = readRegistry().modules[name]?.let { File(modulesDir, it) } ?: File(modulesDir, name)

    /** The file initModel opens of an imported model, as it would pick it; the folder when nothing in it opens */
    private fun importedFile(model: ImportedModel): File =
        (ImportedModels.resolve(ModelFormats.scan(model.dir), "imported model '${model.name}'") { null } as? Resolution.Chosen)?.candidate?.file ?: model.dir

    private fun builtModels(): List<Pair<String, ModuleManifest>> {
        val registered = readRegistry().modules.entries.associate { (name, folder) -> folder to name }
        return modulesDir.listFiles { f -> f.isDirectory && File(f, "module.json").isFile }.orEmpty().sortedBy { it.name }
            .mapNotNull { dir -> runCatching { readStoredManifest(dir) }.getOrNull()?.let { (registered[dir.name] ?: dir.name) to it } }
    }

    /** Every model of AMP by name, with its kind, for a pick */
    internal fun names(): List<Pair<String, String>> =
        builtModels().map { it.first to "intent" } + TextModels.names().map { it to "text" } +
            ImportedList.list(ModelFolders.amp).map { it.name to listOfNotNull(it.type, it.format?.label).joinToString(" · ") }

    private fun printInfo(name: String, m: ModuleManifest) {
        println("$name: an intent model" + (m.description?.let { ", $it" } ?: ""))
        println("  labels: ${m.labels.joinToString(", ")}")
        println("  encoder: ${m.encoder}, ${m.format}, ${m.inputDim} in, ${m.outputDim} out")
        println("  version: ${m.version ?: "none kept"}" + (m.kind?.let { " ($it)" } ?: "") + ", built ${m.createdAt.take(19).replace('T', ' ')}")
        m.data?.let { println("  data: $it" + (m.trainRows?.let { r -> ", $r training rows" } ?: "") + (m.validationRows?.let { r -> ", $r validation rows" } ?: "")) }
        m.architecture?.let { println("  head: $it" + (m.epochs?.let { e -> ", $e epochs" } ?: "") + (m.learningRate?.let { r -> ", rate $r" } ?: "")) }
        m.trainAccuracy?.let { println("  training accuracy: ${"%.3f".format(it)}" + (m.finalLoss?.let { l -> ", final loss ${"%.4f".format(l)}" } ?: "")) }
        if (m.fineTunedOn.isNotEmpty()) println("  fine-tuned on: ${m.fineTunedOn.joinToString(", ")}")
        MetricsReport.load(name).runs.lastOrNull()?.let { r -> println("  last validation: accuracy ${"%.3f".format(r.accuracy)}, macro F1 ${"%.3f".format(r.macroF1)} on ${r.validation} (${r.validationSize} rows)") }
        ModelGroups.ofModel(name).takeIf { it.isNotEmpty() }?.let { println("  groups: ${it.joinToString(", ")}") }
        val serving = readServing(name)
        println("  serving: ${serving.url(name)}" + if (ModelServer.isListening(name)) " (listening)" else "")
    }
}

object GroupsCommand : Command("group", "Models asked together, merged graphs") {
    override val actions = listOf(
        "group list" to "every group and merged graph",
        "group info <merged>" to "what was merged into it",
        "group json <merged> [<model>]" to "its record as JSON, with debugParams and checkRules to fill in; of one model with its name",
        "group json <merged> --edit" to "opens the record in your editor",
        "group check <merged> [--offline] [--allow-finetuned]" to "checks it against the models it was made of, and by the checkRules of its record",
        "group debug --on <merged> [--paramsFrom <set>]" to "runs it model by model on the debugParams of its record",
        "group import <merged.onnx> [--name <name>]" to "adds a graph merged elsewhere",
        "group rename <merged> <name>" to "renames a merged graph",
        "group graph <name> [--port 8080] [--no-open]" to "its graph, in the browser",
        "group add <group> <model>..." to "makes a group, or adds to it; --env picks the env",
        "group remove <group> [<model>]" to "removes a model, or the whole group",
        "group open <group> [text...]" to "each model's answer, then the vote",
    )
    override val valued = setOf("--env", "--port", "--name", "--on", "--paramsFrom")
    override val switches = setOf("--no-open", "--offline", "--allow-finetuned", "--edit")

    /** The one merged graph called [name]; null after saying why not */
    private fun merged(name: String): MergedGraphs.Merged? {
        val found = MergedGraphs.at(name)
        if (found.size > 1) fail("Several merged graphs are called '$name': ${found.joinToString { it.file.path }}. group import <file> --name <name> gives one a name of its own")
        else if (found.isEmpty()) fail(MergedGraphs.problem(name) ?: "No merged graph '$name'; group list names them")
        return found.singleOrNull()
    }

    private fun info(m: MergedGraphs.Merged) {
        println("${m.name}: ${m.parts.size} models merged ${if (m.how == "parallel") "side by side" else "one after another"}, ${m.createdAt.take(10)}")
        println("  file: ${m.file.shown}, ${bytes(m.files.sumOf { it.length() })}, ${m.nodes} operators, ran on ${m.runtime}")
        println("  inputs: ${m.inputs.joinToString(", ")}")
        println("  outputs: ${m.outputs.joinToString(", ")}")
        fun parts(parts: List<MergedGraphs.Part>, indent: String) {
            for (p in parts) {
                println("$indent${p.key}: ${p.file.shown}${if (p.file.isFile) "" else " (gone)"}, SHA-256 ${p.sha256.take(12)}")
                p.inputs.forEach { (name, port) -> println("$indent  input $name: " + (port.name ?: "from ${port.fromOutput} of ${port.fromModel}")) }
                p.outputs.forEach { (name, port) -> println("$indent  output $name: " + (port.name ?: "into the next")) }
                if (p.debugParams.isNotEmpty()) println("$indent  debugParams: ${p.debugParams.keys.joinToString(", ")}")
                if (p.checkRules.isNotEmpty()) println("$indent  checkRules: ${p.checkRules.keys.joinToString(", ")}")
                parts(p.parts, "$indent  ")
            }
        }
        parts(m.parts, "  ")
    }

    private fun check(m: MergedGraphs.Merged, offline: Boolean, allowFineTuned: Boolean): Int {
        val wrong = mutableListOf<String>()
        fun line(ok: Boolean?, text: String) {
            println("  ${when (ok) { true -> "ok     "; false -> "wrong  "; null -> "unsure " }} $text")
            if (ok == false) wrong += text
        }
        println("${m.name}: ${m.file.shown}")
        val changed = MergeChecks.changed(m)
        line(changed == null, changed?.let { "the merged file: $it" } ?: "the merged file is the one its record names")
        val sources = MergeChecks.sources(m.parts, origin = if (offline) null else { file -> ModelOrigins.of(file) })
        for (s in sources) {
            line(s.problem == null, "${s.key}: " + (s.problem ?: ("the file that was merged" + if (s.moved) ", now at ${s.file!!.shown}" else "")))
            val o = s.origin ?: continue
            if (o.repo == null) { line(null, "${s.key}: ${o.note ?: "it did not come from the Hub, so its version can't be told"}"); continue }
            val at = "${o.repo} at ${o.revision?.take(8)}"
            line(o.matches, "${s.key}: " + when (o.matches) { true -> "as $at has it"; false -> "not what $at has: ${o.problem}"; null -> "can't be compared with $at" } +
                when (o.latest) { true -> ", which is the newest"; false -> "; the Hub has a newer one"; null -> "" })
            when {
                o.fineTunedFrom != null -> line(if (allowFineTuned) null else false, "${s.key}: published as a fine-tune of ${o.fineTunedFrom} (${o.lineage.joinToString("; ")})")
                // The Hub has only what a model's authors say of it: no word of a fine-tune is no proof
                else -> line(null, "${s.key}: nothing on the Hub says it is a fine-tune" + (o.lineage + listOfNotNull(o.note)).joinToString("") { "; $it" })
            }
            if (o.fineTunedFrom != null) o.note?.let { line(null, "${s.key}: $it") }
        }
        val files = files(sources)
        val walk = MergeChecks.walk(m, files)
        val compared = MergeChecks.compare(m, walk)
        compared.problem?.let { line(false, "not compared with its models: $it") }
        compared.outputs.forEach { o -> line(o.same, said(o)) }
        MergeRules.check(m, files, walk).forEach { r -> line(r.problem == null, "${r.model}: your rule \"${r.name}\"" + (r.problem?.let { ": $it" } ?: "")) }
        if (wrong.isEmpty()) { println("'${m.name}' holds up"); return Vektor.EXIT_OK }
        return fail("'${m.name}' has ${wrong.size} thing${if (wrong.size == 1) "" else "s"} wrong, above")
    }

    private fun files(sources: List<MergeChecks.Source>): Map<String, File> = sources.mapNotNull { s -> s.file?.let { s.key to it } }.toMap()

    private fun said(o: MergeChecks.Output) = "${o.model}: ${o.name} " + when {
        o.difference == 0.0 -> "is the same from the merged graph"
        o.difference.isInfinite() -> "is not comparable: another shape, other whole numbers, or NaN"
        else -> "is ${"%.1e".format(o.difference)} off at most from the merged graph, its largest value ${"%.1e".format(o.largest)}"
    }

    /** What goes into and out of each model of [m], for the set [asked] of its debugParams, or each of them */
    private fun debug(m: MergedGraphs.Merged, asked: String?): Int {
        val sets = MergeDebug.sets(m)
        if (sets.isEmpty()) return fail("'${m.name}' has no debugParams yet. group json ${m.name.quoted()} --edit puts them into its record and opens it: \"debugParams\": { \"one\": [] }")
        if (asked != null && asked !in sets) return fail("'${m.name}' has no debugParams \"$asked\", only ${sets.keys.joinToString { "\"$it\"" }}")
        val sources = MergeChecks.sources(m.parts.map { it.copy(parts = emptyList()) })
        sources.firstOrNull { it.file == null }?.let { return fail("${it.key}: ${it.problem}") }
        var wrong = false
        for (set in asked?.let(::listOf) ?: sets.keys) {
            val run = MergeDebug.run(m, set, files(sources))
            println("${m.name} on debugParams \"$set\"")
            for (step in run.walk.steps) {
                println("  ${step.model}")
                step.given.forEach { println("    in   ${it.name} ${MergeDebug.said(it.tensor)}" + Style.dim("  (${it.from})")) }
                step.gave.forEach { (name, tensor) -> println("    out  $name ${MergeDebug.said(tensor)}"); if (MergeDebug.broken(tensor) != null) wrong = true }
                step.problem?.let { println("    failed: $it"); wrong = true }
            }
            if (run.walk.problem != null) continue
            println("  merged graph")
            if (run.walk.apart != null) println("    not run: ${run.walk.apart}")
            else run.compared.problem?.let { println("    failed: $it"); wrong = true }
            run.compared.outputs.forEach { println("    ${if (it.same) "ok    " else "wrong "} ${said(it)}"); if (!it.same) wrong = true }
        }
        return if (wrong) Vektor.EXIT_ERROR else Vektor.EXIT_OK
    }

    /** The record of the merge [name] in an editor, the keys to fill in put there first; one broken by an edit before opens too */
    private fun edit(name: String): Int {
        val record = if (MergedGraphs.at(name).isEmpty()) MergedGraphs.recordAt(name) else merged(name)?.let { OnnxMerges.recordOf(it.file) } ?: return Vektor.EXIT_ERROR
        if (record == null) return fail("No merged graph '$name'; group list names them")
        MergeTemplate.fill(record)
        if (!editFiles(listOf(record.path))) println(record.path)
        else {
            MergedGraphs.problem(record.path)?.let { return fail("$it. It is as you left it; group json ${name.quoted()} --edit opens it again") }
            println("${record.shown} can be read. group debug --on ${name.quoted()} runs its debugParams, group check ${name.quoted()} holds it to its checkRules")
        }
        return Vektor.EXIT_OK
    }

    /** The merged graph called [name], else one of the models of the group of that name */
    private fun graph(name: String, env: String, flags: Flags): Int {
        val models = (ModelGroups.find(name, env) ?: ModelGroups.find(name))?.models.orEmpty()
        val merged = MergedGraphs.named(name)
        val model = when {
            merged.size == 1 -> merged.single().file.path
            merged.isNotEmpty() || models.isEmpty() -> name
            models.size == 1 -> models.single()
            !Picker.possible -> return fail("'$name' is a group, its models aren't one graph; say which: ${models.joinToString(", ") { "vektor model graph $it" }}")
            else -> Picker.pick("Which model of '$name'?", models.mapIndexed { i, m -> Picker.Line.Row(i, m) }, setOf(0), several = false, status = { "" }, enter = "opens its graph")
                ?.firstOrNull()?.let(models::get) ?: return Vektor.EXIT_OK
        }
        return OnnxCommand.view(model, flags)
    }

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        val env = flags.valueOf("--env") ?: options.env ?: DEFAULT_ENV
        return when (action) {
                "list" -> {
                    val groups = ModelGroups.all()
                    val merged = MergedGraphs.all()
                    if (groups.isEmpty() && merged.isEmpty()) println("No groups; group add <group> <model>... makes one, onnx merge <a> <b> -o ab.onnx one graph of several models")
                    else printTable(listOf("Name", "Env", "Models", "File"), groups.map { g -> listOf(g.name, g.env, g.models.joinToString(", "), "") } +
                        merged.map { m -> listOf(m.name, "merged (${m.how})", m.parts.joinToString(", ") { it.key }, m.file.shown) })
                    Vektor.EXIT_OK
                }
                "info" -> {
                    info(merged(flags.requireWord(0, "the merged graph's name") ?: return Vektor.EXIT_USAGE) ?: return Vektor.EXIT_ERROR)
                    Vektor.EXIT_OK
                }
                "json" -> {
                    val name = flags.requireWord(0, "the merged graph's name") ?: return Vektor.EXIT_USAGE
                    if (flags.has("--edit")) return edit(name)
                    val m = merged(name) ?: return Vektor.EXIT_ERROR
                    val json = try { MergeTemplate.of(m, flags.words.getOrNull(1)) } catch (e: IllegalArgumentException) { return fail(e.message ?: "its record can't be read") }
                    println(json)
                    // Apart from the JSON, which may go into a file
                    System.err.println(Style.dim("${OnnxMerges.recordOf(m.file).shown} is where it is; group json ${m.name.quoted()} --edit opens it"))
                    Vektor.EXIT_OK
                }
                "check" -> check(merged(flags.requireWord(0, "the merged graph's name") ?: return Vektor.EXIT_USAGE) ?: return Vektor.EXIT_ERROR, flags.has("--offline"), flags.has("--allow-finetuned"))
                "debug" -> {
                    if (flags.words.isNotEmpty()) return failUsage("debug takes the merged graph with --on ${flags.words.first()}")
                    debug(merged(flags.valueOf("--on") ?: return failUsage("debug needs --on, the merged graph's name")) ?: return Vektor.EXIT_ERROR, flags.valueOf("--paramsFrom"))
                }
                "import" -> {
                    val file = File(flags.requireWord(0, "the merged .onnx file") ?: return Vektor.EXIT_USAGE)
                    if (!file.isFile) return fail("No file ${file.path}")
                    val kept = MergedGraphs.keep(file, flags.valueOf("--name") ?: file.nameWithoutExtension) ?: return fail("${file.path} has no record of a merge beside it (${file.nameWithoutExtension}.json); onnx merge writes one")
                    println("'${kept.name}' is among the models: ${kept.file.shown}; initModel(${kept.name.quoted()}) opens it")
                    Vektor.EXIT_OK
                }
                "rename" -> {
                    val name = flags.requireWord(0, "the merged graph's name") ?: return Vektor.EXIT_USAGE
                    val new = flags.requireWord(1, "its new name") ?: return Vektor.EXIT_USAGE
                    val m = merged(name) ?: return Vektor.EXIT_ERROR
                    HeadlessVektor.terminate(name)
                    println("'$name' is '${MergedGraphs.rename(m, new).name}' now")
                    Vektor.EXIT_OK
                }
                "graph" -> graph(flags.requireWord(0, "the name of a merged graph or a group") ?: return Vektor.EXIT_USAGE, env, flags)
                "add" -> {
                    val group = flags.requireWord(0, "the group's name") ?: return Vektor.EXIT_USAGE
                    val models = flags.words.drop(1)
                    if (models.isEmpty()) return failUsage("add needs the models to put in '$group'")
                    val made = ModelGroups.create(group, models, env)
                    println("'${made.name}' in env '${made.env}' holds ${made.models.joinToString(", ")}")
                    Vektor.EXIT_OK
                }
                "remove" -> {
                    val group = flags.requireWord(0, "the group's name") ?: return Vektor.EXIT_USAGE
                    val model = flags.words.getOrNull(1)
                    // A group of models asked together comes first: its name is its env's, and nothing is deleted with it
                    if (ModelGroups.find(group, env) == null && MergedGraphs.named(group).isNotEmpty()) {
                        if (model != null) return fail("'$group' is one graph: '$model' can't be taken out of it. onnx merge the others again")
                        val m = merged(group) ?: return Vektor.EXIT_ERROR
                        HeadlessVektor.terminate(group)
                        println(if (MergedGraphs.remove(m)) "merged graph '$group' removed; the models it was made from stay" else "merged graph '$group' is no longer listed; its file stays, ${m.file.shown}")
                        return Vektor.EXIT_OK
                    }
                    val done = if (model == null) ModelGroups.delete(group, env) else ModelGroups.remove(group, model, env)
                    if (!done) return fail("No group '$group' in env '$env'; group list names them")
                    println(if (model == null) "'$group' removed from env '$env'; its models stay" else "'$model' taken out of '$group'")
                    Vektor.EXIT_OK
                }
                "open" -> {
                    val group = flags.requireWord(0, "the group's name") ?: return Vektor.EXIT_USAGE
                    val found = ModelGroups.find(group, env) ?: ModelGroups.find(group) ?: return fail("No group '$group'; group list names them")
                    val swarm = Output.withInternalShown { ModelGroups.open(group, found.env) }
                    try {
                        val texts = flags.words.drop(1).ifEmpty { generateSequence { readLine() }.toList() }
                        // One ask a text: each model's answer is a console line of the swarm's own, then the vote
                        texts.filter { it.isNotBlank() }.forEach { text -> println("vote: ${runCatching { swarm.vote(text) }.getOrElse { "none" }}") }
                    } finally {
                        ModelGroups.closeAll()
                    }
                    Vektor.EXIT_OK
                }
                else -> null
            }
    }
}

object PackagesCommand : Command("package", "Package jars") {
    override val actions = listOf(
        "package list" to "your jars, and the env's Maven packages",
        "package search [query] [--repo owner/name]" to "jars on GitHub",
        "package add <file.jar | x.jar>" to "adds a file, or downloads by name",
        "package maven <group:module:version>" to "adds a Maven package to the env; --env picks it",
        "package test <x.jar>" to "runs the jar's tests",
        "package info <x.jar>" to "what it is and whether it opens",
        "package config [x.jar]" to "its config, or that of every jar",
        "package config <x.jar> key=value... [--file f] [--all-jars] [--add]" to "sets keys; --all-jars in every jar that has the file",
        "package config <x.jar> --file f --from <path>" to "copies a config file in",
        "package config <x.jar> --edit" to "opens its config in your editor",
        "package setup <x.jar>" to "asks for each key",
    )
    override val valued = setOf("--env", "--repo", "--file", "--from")
    override val switches = setOf("--add", "--all-jars", "--edit")

    private val pluginDir: File get() = File(AmpFolder.dir, "pluginDir")
    private const val LABEL = 14

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                val jars = pluginDir.listFiles { f -> f.isFile && f.extension == "jar" }.orEmpty().sortedBy { it.name }
                if (jars.isEmpty()) println("No jars in ${pluginDir.shown}")
                else printTable(listOf("Jar", "Name", "Version", "Size", "About"), jars.map { jar ->
                    val meta = PackageMetadata.read(jar)
                    listOf(jar.name, meta?.name ?: "", meta?.version ?: "", "${jar.length() shr 10} KB", meta?.description?.take(60) ?: "")
                })
                val env = ScriptEnvironments.peek(flags.valueOf("--env") ?: options.env ?: DEFAULT_ENV)
                val maven = env.mavenPackages()
                if (maven.isNotEmpty()) {
                    println("Maven packages of env '${env.name}':")
                    printTable(listOf("  Package", "Resolved", "Jar"), maven.map { listOf("  " + it.declared, it.resolved?.takeIf { r -> r != it.declared } ?: "", it.jar?.name ?: "not cached") })
                }
                Vektor.EXIT_OK
            }
            "search" -> search(flags.words.joinToString(" ").trim(), flags.valueOf("--repo"))
            "config" -> PackageConfigCli.config(flags)
            "setup" -> PackageConfigCli.setup(flags)
            "add" -> {
                val path = flags.requireWord(0, "the jar file") ?: return Vektor.EXIT_USAGE
                val file = File(path)
                if (!file.isFile && '/' !in path && path.endsWith(".jar", ignoreCase = true)) {
                    val problems = mutableListOf<String>()
                    val fetched = runCatching { JarPackages.fetch(path, problems) }.getOrElse { return fail("$path: ${it.message}") }
                        ?: return fail("No file $path, and no GitHub repository of AMP/github.json has it" + problems.joinToString("") { "; $it" })
                    println("${fetched.name} is in ${pluginDir.shown} (${JarPackages.check(fetched).describe}); initModel(\"${fetched.name}\") opens it")
                    return Vektor.EXIT_OK
                }
                if (!file.isFile) return fail("No file $path")
                val check = JarPackages.check(file)
                if (!check.ok) return fail("${file.name}: ${check.describe}")
                pluginDir.mkdirs()
                val target = File(pluginDir, file.name)
                file.copyTo(target, overwrite = true)
                println("${file.name} is in ${pluginDir.shown} (${check.describe}); initModel(\"${file.name}\") opens it")
                Vektor.EXIT_OK
            }
            "maven" -> {
                val notation = flags.requireWord(0, "the Maven coordinate, group:module:version") ?: return Vektor.EXIT_USAGE
                val env = ScriptEnvironments.open(flags.valueOf("--env") ?: options.env ?: DEFAULT_ENV)
                Output.withInternalShown { env.import(notation) }
                Vektor.EXIT_OK
            }
            "test" -> {
                val name = flags.requireWord(0, "the jar's name") ?: return Vektor.EXIT_USAGE
                val report = Output.withInternalShown { JarPackages.test(name) }
                if (report.ok) Vektor.EXIT_OK else Vektor.EXIT_ERROR
            }
            "info" -> {
                val name = flags.requireWord(0, "the jar's name") ?: return Vektor.EXIT_USAGE
                val (file, where) = runCatching { JarPackages.resolve(name) }.getOrElse { return fail("$name: ${it.message}") }
                    ?: return fail("No package '$name': not in the env, AMP/pluginDir, as a path or in the GitHub repositories of AMP/github.json")
                if (info(file, where)) Vektor.EXIT_OK else Vektor.EXIT_ERROR
            }
            else -> null
        }
    }

    /** The jars the GitHub repositories offer, as a table; a jar already in AMP/pluginDir with its version and description */
    private fun search(query: String, only: String?): Int {
        val repos = only?.let { listOf(it) } ?: GitHubJars.settings().repos
        val problems = mutableListOf<String>()
        val listed = repos.associateWith { repo -> runCatching { GitHubJars.list(repo) }.onFailure { problems += "$repo: ${it.message}" }.getOrDefault(emptyList()) }
        val words = query.lowercase().split(' ').filter { it.isNotBlank() }
        val rows = listed.values.flatten().distinctBy { it.name }.sortedBy { it.name }.map { jar ->
            val local = File(pluginDir, jar.name).takeIf { it.isFile }?.let { PackageMetadata.read(it) to it }
            Triple(jar, local, local?.first?.description.orEmpty())
        }.filter { (jar, _, description) -> words.all { w -> w in jar.name.lowercase().removeSuffix(".jar") || w in description.lowercase() } }
        problems.forEach { System.err.println(Style.error(it)) }
        val from = if (repos.size == 1) repos.single() else "${repos.size} repositories"
        if (rows.isEmpty()) {
            println(if (query.isEmpty()) "No jars in $from" else "No jar in $from matches '$query'")
            val empty = listed.filterValues { it.isEmpty() }.keys
            if (empty.isNotEmpty()) println(Style.dim(
                if (System.getenv("GITHUB_TOKEN").isNullOrBlank() && GitHubJars.settings().token.isNullOrBlank()) "A private repository lists nothing without GITHUB_TOKEN or a \"token\" in AMP/github.json"
                else "Check that ${empty.joinToString(", ")} exist${if (empty.size == 1) "s" else ""} and the token can read ${if (empty.size == 1) "it" else "them"}"
            ))
            return if (problems.isEmpty()) Vektor.EXIT_OK else Vektor.EXIT_ERROR
        }
        println(Style.dim("${rows.size} jar${if (rows.size == 1) "" else "s"} in $from" + if (query.isEmpty()) "" else " matching '$query'"))
        val width = terminalWidth() - 1
        val cells = rows.map { (jar, local, description) ->
            listOf(jar.name, "${(jar.size + 1023) shr 10} KB", if (repos.size == 1) jar.release ?: "" else jar.repo + (jar.release?.let { " $it" } ?: ""),
                local?.let { (m, _) -> "Added" + (m?.version?.let { v -> " $v" } ?: "") } ?: "", description)
        }
        // A column no jar fills (no releases, nothing added yet) is left out
        val shown = (0 until 4).filter { c -> cells.any { it[c].isNotEmpty() } }
        val widths = (0 until 4).map { c -> cells.maxOf { it[c].length } }
        val paints = listOf<(String) -> String>(Style::accent, { it }, Style::dim, Style::ok)
        cells.forEach { row ->
            val head = shown.joinToString("  ") { c -> paints[c](row[c].padEnd(widths[c])) }
            val used = shown.sumOf { widths[it] + 2 }
            val rest = row[4].let { d -> if (d.length > width - used) d.take((width - used - 1).coerceAtLeast(0)).trimEnd() + "…" else d }
            println((head + "  " + Style.dim(rest)).trimEnd())
        }
        println(Style.dim("vektor package info <x.jar> downloads one and says what it holds; vektor package add <x.jar> keeps it in AMP/pluginDir"))
        return if (problems.isEmpty()) Vektor.EXIT_OK else Vektor.EXIT_ERROR
    }

    /** What the jar says of itself and whether it opens here, as labelled rows; true when it opens */
    private fun info(file: File, where: String): Boolean {
        val meta = PackageMetadata.read(file)
        val check = JarPackages.check(file)
        val width = terminalWidth() - 1
        val indent = " ".repeat(2 + LABEL)
        fun wrapped(text: String) = wrap(text, width, indent, indent).removePrefix(indent)
        fun row(label: String, value: String) = println(Style.dim("  " + label.padEnd(LABEL)) + value)
        fun more(value: String) = println(indent + value)

        println(Style.accent(file.name) + (meta?.name?.let { n -> "  " + n + (meta.version?.let { v -> " $v" } ?: "") } ?: ""))
        meta?.description?.let { println(wrap(it, width)) }
        println()
        row("Found in", where)
        more(Style.dim(file.shown))
        row("Size", "${(file.length() + 1023) shr 10} KB")
        JarPackages.origin(file.name)?.let { o -> row("From", (o.repo?.let { "$it  " } ?: "") + Style.dim(o.page.ifBlank { o.url })) }
        meta?.java?.let { row("Java", "$it or newer") }
        row("Class", check.entryClass ?: meta?.entry ?: Style.error("none"))
        val dir = PackageMetadata.configDir(file.name)
        meta?.config?.forEach { c ->
            val d = PackageConfigFiles.Declared(c, File(dir, c.file))
            row("Config", c.file + "  " + PackageConfigCli.state(d))
            c.description?.let { more(Style.dim(wrapped(it))) }
            if (d.file.isFile) more(Style.dim(d.file.shown))
        }
        if (meta?.config?.isNotEmpty() == true) more(Style.dim("vektor package setup ${file.name} fills them in"))
        meta?.env?.forEach { v ->
            val set = !System.getenv(v.name).isNullOrEmpty()
            row("Environment", "\$${v.name}  " + when { set -> Style.ok("set"); v.required -> Style.error("not set, required"); else -> Style.dim("not set, optional") })
            v.description?.let { more(Style.dim(wrapped(it))) }
        }
        meta?.tests?.takeIf { it.isNotEmpty() }?.let { tests -> row("Tests", wrapped("${tests.size}: " + tests.joinToString(", ") { it.title })) }
        PackageMetadata.lastReport(file.name)?.let { r -> row("Last test run", (if (r.ok) Style::ok else Style::error)(r.summary())) }
        meta?.flags?.takeIf { it.isNotEmpty() }?.let { flags -> row("Flags", flags.joinToString(", ") { it.text }) }
        meta?.notes?.let { row("Notes", wrapped(it)) }
        if (meta == null) row("Metadata", Style.warn("none: no META-INF/vektor/package.json or sidecar"))
        val blockers = PackageMetadata.blockers(file.name, meta)
        row("Opens here", when {
            !check.ok -> Style.error(wrapped("No: ${check.problem}"))
            blockers.isNotEmpty() -> Style.error(wrapped("Not yet: " + blockers.joinToString(", ") { it.name } + " first"))
            else -> Style.ok(if (check.vektorPackage) "Yes, implements VektorPackage" else "Yes, run(String) and close() by shape")
        })
        return check.ok
    }
}

object HfCommand : Command("hf", "Find and import from Hugging Face") {
    override val actions = listOf(
        "hf search [query] [--format f] [--task t] [--size n] [--limit n]" to "models on the Hub. --format: supported, onnx, torchscript, tensorflow, tflite, safetensors, pytorch-weights, gguf, keras. --size: 1B, 100M-1B, 1B-",
        "hf info <repo>" to "its files that run here, and its labels",
        "hf verify <name>" to "checks the files against the Hub",
        "hf import <repo> [--model-name <name>] [--take <number or file>]" to "downloads a model; HF_TOKEN for gated ones",
    )
    override val valued = setOf("--format", "--task", "--size", "--limit", "--model-name", "--take")

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return try {
            when (action) {
                "search" -> {
                    val query = flags.words.joinToString(" ")
                    val format = flags.valueOf("--format")?.let { HfSearchFormat.fromScriptName(it) ?: return failUsage("--format is one of ${HfSearchFormat.allSearchFormats.joinToString { f -> f.key }}") } ?: HfSearchFormat.AnyFormat
                    val kind = flags.valueOf("--task")?.let { HfSearchKind.fromTaskName(it) ?: return failUsage("--task is one of ${HfSearchKind.allSearchKinds.mapNotNull { k -> k.pipelineTag }.joinToString()}") } ?: HfSearchKind.ANY
                    val limit = flags.valueOf("--limit")?.let { it.toIntOrNull()?.takeIf { n -> n > 0 } ?: return failUsage("--limit needs a number above 0") } ?: 20
                    val size = flags.valueOf("--size")?.let { HfSize.parse(it) ?: return failUsage("--size is ${HfSize.FORMS}, not '$it'") }
                    val page = runBlocking { HfImports.search(query, format, kind, limit = limit, size = size) }
                    if (page.results.isEmpty()) println("Nothing on the Hub matches '$query'" + (if (format == HfSearchFormat.AnyFormat) "" else " with a ${format.label.lowercase()} file") + (size?.let { " of $it" } ?: ""))
                    else printTable(listOfNotNull("Repo", "Task", "Size".takeIf { size != null }, "Downloads", "Likes", "Formats"), page.results.take(limit).map { r ->
                        listOfNotNull(r.id, HfSearchKind.labelForPipelineTag(r.task) ?: "", r.parameters?.let { "${HfSize.count(it)} params" }.takeIf { size != null }, "${r.downloads} downloads", "${r.likes} likes", if (r.filesKnown) r.formats.sortedBy { it.importRank }.joinToString(", ") { it.shown } else "files not listed")
                    })
                    Vektor.EXIT_OK
                }
                "info" -> {
                    val input = flags.requireWord(0, "the repo, owner/name or its address") ?: return Vektor.EXIT_USAGE
                    val repo = runBlocking { HfImports.lookUp(input) }
                    val listing = repo.listing
                    println("${repo.id} (${repo.sha.take(8)})" + (repo.task?.let { ", ${HfSearchKind.labelForPipelineTag(it)}" } ?: "") + if (repo.gated) ", gated" else "")
                    val pick = listing.defaultPick(repo.asked)?.let(listing::pick)
                    listing.candidates.forEach { c ->
                        val mark = when (c) { pick?.candidate -> "  <- what import takes"; in pick?.also.orEmpty() -> "  <- with it, as its pair"; else -> "" }
                        // The size is the model's whole: its file and the external data (.onnx_data) it can't run without
                        val data = c.parts.filter { it.path.startsWith("${c.main.path}.data") || it.path.startsWith("${c.main.path}_data") }
                        val size = if (c.files.any { it.size != null }) " (${bytes(c.size)}" + (if (data.isEmpty()) "" else ", with its external data") + ")" else ""
                        println("  ${c.format.shown}: ${c.main.path}$size$mark")
                    }
                    if (listing.candidates.isEmpty()) println("  no model file among its ${repo.files.size} files")
                    else if (pick != null && pick.format.opener == null) println("  warning: ${pick.format.label} is not supported yet: it imports, but initModel refuses it until it has a loader")
                    repo.config?.describeLabels()?.let { println("  labels: $it") }
                    Vektor.EXIT_OK
                }
                "verify" -> {
                    val name = flags.requireWord(0, "the model's name") ?: return Vektor.EXIT_USAGE
                    val problems = ImportedList.verify(AmpModelName(name))
                        ?: return fail("No model '$name' from the Hub in ${ModelFolders.amp.root.shown}: none of that name, or it has no source.json to check by")
                    if (problems.isNotEmpty()) {
                        problems.forEach { println("  $it") }
                        return fail("'$name' is not as it was imported: remove it (vektor model remove $name) and import it again")
                    }
                    println("'$name' is as it was imported: every file of its source.json is there, of the size and SHA-256 it came with")
                    Vektor.EXIT_OK
                }
                "import" -> {
                    val input = flags.requireWord(0, "the repo, owner/name or its address") ?: return Vektor.EXIT_USAGE
                    val take = flags.valueOf("--take")
                    val choose: (HfMenu) -> HfPick? = { menu -> if (take != null) menu.choose(take) else chooseAtTerminal(menu) }
                    Output.withInternalShown { HfImports.ensure(input, flags.valueOf("--model-name").orEmpty(), say = { println(it) }, choose = choose) }
                    Vektor.EXIT_OK
                }
                else -> null
            }
        } catch (e: HfException) {
            fail(e.message ?: e.problem.name)
        }
    }
}


/**
 * The file, or a pair's files, to take, picked with the arrow keys at the terminal: the marked ones are taken by
 * default, Enter imports, n leaves (null). Without a terminal (a pipe, a script) the menu is printed and the marked
 * ones are taken without asking.
 */
private fun chooseAtTerminal(menu: HfMenu): HfPick? {
    if (System.console() == null) {
        println(menu.text())
        return menu.choose("")
    }
    val pair = menu.pair
    val lines = buildList {
        if (pair != null) {
            add(Picker.Line.Header("encoders"))
            pair.encoders.forEach { add(Picker.Line.Row(menu.items.indexOf(it), menu.label(it))) }
            add(Picker.Line.Header("decoders"))
            pair.decoders.forEach { add(Picker.Line.Row(menu.items.indexOf(it), menu.label(it))) }
        } else menu.items.forEachIndexed { i, c -> add(Picker.Line.Row(i, menu.label(c))) }
    }
    fun numbers(rows: Set<Int>) = rows.sorted().joinToString(" ") { "${it + 1}" }
    val chosen = Picker.pick(
        menu.title(), lines, menu.taken.map { menu.items.indexOf(it) }.toSet(), several = pair != null,
        status = { rows -> runCatching { "Take ${numbers(rows)}, ${bytes(menu.choose(numbers(rows)).size)}" }.getOrElse { Style.error(it.message ?: "not a choice") } },
        footer = menu.footer(),
    ) ?: return null
    return menu.choose(numbers(chosen))
}
