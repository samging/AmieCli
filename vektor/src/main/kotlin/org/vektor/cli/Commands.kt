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

import org.vektor.api.VInterp
import org.example.project.VektorBuild
import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.export.BundleManifest
import org.example.project.components.terminal.window.controller.export.ExportCommand
import org.example.project.components.terminal.window.controller.export.ExportFormats
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.script.ScriptTemplate
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import java.io.File

/**
 * A subcommand: `vektor <name> <action> [args]`, each with --help. [actions] are its forms, one line each, which the
 * help lists and [run] dispatches on the first word.
 */
abstract class Command(val name: String, /** What it is for, in a few words */ val summary: String) {
    /** Each action's usage line and what it does, in the help's order */
    abstract val actions: List<Pair<String, String>>

    /** The options the actions take a value for (`--port 8765`), so [Flags] reads them as such */
    open val valued: Set<String> = emptySet()
    /** The options the actions take without a value (`--no-open`); one in neither set is refused */
    open val switches: Set<String> = emptySet()
    /** Whether what follows [action]'s first word belongs to the script it runs, options too */
    protected open fun passesOn(action: String): Boolean = false

    /** Whether [word] is one of its actions, as the help names them */
    fun hasAction(word: String): Boolean = word.isNotEmpty() && actions.any { it.first.split(' ').getOrNull(1) == word }

    /** The action `vektor <name>` alone does; without one, the bare name prints the help */
    open val defaultAction: String? = null

    /** The first line of the help, what the command line looks like */
    open val usage: String get() = "vektor $name <action> [args]"

    /** The usage and what it is for, then the actions, each with what it does beside it, or under it where it is long */
    val help: String get() = "usage: $usage\n$summary\n\n" + Table.entries(actions, proseWidth())

    open fun run(args: List<String>, options: Options): Int {
        defaultAction?.let { if (args.isEmpty()) return run(listOf(it), options) }
        if (args.isEmpty() || args.any { it == "--help" || it == "-h" }) {
            println(help)
            return if (args.isEmpty()) Vektor.EXIT_USAGE else Vektor.EXIT_OK
        }
        val flags = Flags(args.drop(1), valued, switches, passesOn(args.first()))
        flags.problem?.let { problem ->
            val before = CommandLine.OPTIONS.any { it == problem.removePrefix("Unknown option ") }
            return failUsage("$problem for $name ${args.first()}" + if (before) "; it goes before the command: vektor ${problem.substringAfterLast(' ')} ... $name" else "")
        }
        return try {
                perform(args.first(), flags, options) ?: failUsage("No action '${args.first()}' for $name")
            } catch (e: Exception) {
                fail(e.message ?: e.javaClass.simpleName)
            }
    }

    /** Does [action] with [flags]; null when there is no such action, so the help is printed */
    protected abstract fun perform(action: String, flags: Flags, options: Options): Int?

    protected fun fail(message: String): Int {
        System.err.println(Style.error(message))
        return Vektor.EXIT_ERROR
    }

    protected fun failUsage(message: String): Int {
        System.err.println(Style.error(message))
        System.err.println(help)
        return Vektor.EXIT_USAGE
    }

    /** The positional word at [index], or null after saying what was missing */
    protected fun Flags.requireWord(index: Int, what: String): String? = words.getOrNull(index) ?: null.also { System.err.println(Style.error("Missing: $what")) }

    /** [rows] in columns, [titles] above them at a terminal */
    protected fun printTable(titles: List<String>, rows: List<List<String>>) = Table(titles, rows).print()
}

object Commands {
    /** The commands in the order the help lists them */
    val all: List<Command> by lazy {
        listOf(
            RunCommand, ExamplesCommand, TemplatesCommand, NewCommand, ProjectsCommand, LearnCommand,
            ModelsCommand, GroupsCommand, HfCommand, OnnxCommand,
            ServedCommand, AdapterCommand, SessionsCommand,
            EnvsCommand, PackagesCommand, LibCommand,
        )
    }

    fun find(name: String): Command? = all.firstOrNull { it.name == name }
}

/** `vektor run script.kts`: the command line reads it as the bare file, so this only holds its help */
object RunCommand : Command("run", "Run a script, template or project") {
    override val actions = listOf(
        "run script.kts [args]" to "runs the file; -i then opens the prompt",
        "run \"<title>\" [args]" to "runs a starter or a template",
        "run <project> [args]" to "runs a project",
    )
    override fun perform(action: String, flags: Flags, options: Options): Int? = null
}

/** `vektor new <name> [template ...]`: a project, a folder of AMP/projects grouping templates, with an env of its name */
object NewCommand : Command("new", "New project") {
    override val actions = listOf(
        "new <name> [template ...]" to "makes the project and its env",
    )
    override val usage = "vektor new <name> [template ...]"

    override fun perform(action: String, flags: Flags, options: Options): Int? = make(action, flags.words)

    /** Makes the project [name] with [templates] in it, by name or id; also `vektor project new` */
    fun make(name: String, templates: List<String>): Int {
        val found = templates.map { w -> Starters.template(w)?.id ?: return fail("No template '$w'; template list names them, template new $w makes it") }
        if (!name.matches(Regex("[A-Za-z0-9][A-Za-z0-9._-]*"))) return fail("A project's name is letters, digits, dots, dashes and underscores; '$name' isn't")
        val dir = Projects.dir(name)
        if (dir.exists()) return fail("project '$name' exists already at ${dir.shown}")
        if (name !in ScriptEnvironments.names()) ScriptEnvironments.peek(name).dir.mkdirs()
        dir.mkdirs()
        File(dir, "main.kts").writeText(Projects.starter(name))
        ProjectTemplates.write(name, found.distinct())
        println("project '$name' made at ${dir.shown}, in env '$name'" + (if (found.isEmpty()) "; vektor template new <name> --project $name writes its first template" else " with ${found.distinct().size} template${if (found.distinct().size == 1) "" else "s"}") + "; vektor run $name runs it")
        return Vektor.EXIT_OK
    }
}

/** The projects of the AMP folder: AMP/projects/<name>, each a main.kts and what it writes beside it */
object Projects {
    val root: File get() = File(AmpFolder.dir, "projects")

    fun dir(name: String): File = File(root, name)

    /** The project's main.kts, or null when there is no project of that name */
    fun mainScript(name: String): File? = File(dir(name), "main.kts").takeIf { name.isNotBlank() && !name.contains('/') && it.isFile }

    /** The main.kts a new project starts from: its env, and a line to see it run */
    fun starter(name: String): String = """
        |environment(SettingsEnv("$name"))
        |
        |log("$name: hello")
        |""".trimMargin()
}

/** `vektor example`: the starter scripts by group; a title prints one, `vektor run "<title>"` runs it */
object ExamplesCommand : Command("example", "Starter scripts") {
    override val actions = listOf(
        "example list" to "every starter",
        "example \"<title>\"" to "prints a starter's code",
    )
    override val defaultAction = "list"

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        if (action == "list") {
            Starters.seed()
            Starters.groups.forEachIndexed { i, group ->
                if (i > 0) println()
                println(Style.strong(group))
                Starters.inGroup(group).forEach { println("  ${it.title}") }
            }
            println()
            println(Style.dim("vektor example \"<title>\" prints one, vektor run \"<title>\" runs it; they are in AMP/templates too (vektor template list)"))
            return Vektor.EXIT_OK
        }
        val title = if (action == "show") flags.requireWord(0, "the starter's title") ?: return Vektor.EXIT_USAGE else action
        val starter = Starters.find(title) ?: return fail("No starter '$title'; vektor example lists them")
        println(starter.code)
        return Vektor.EXIT_OK
    }
}

object SessionsCommand : Command("session", "What is open now") {
    override val actions = listOf(
        "session list" to "what is open, in every process",
        "session runs" to "recorded runs of main.kts",
        "session terminate <pid>#<id>" to "closes one; <pid>:all closes all",
    )

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                val open = HeadlessVektor.listSessions()
                val others = LiveView.lines()
                if (open.isEmpty() && others.isEmpty()) println("No open sessions: no process that uses this AMP folder has one (a program through the library, a vektor run or a prompt shows here while it runs)")
                if (open.isNotEmpty()) printTable(listOf("Id", "Name", "Kind", "Held by", "State"), open.map { s -> listOf("#${s.id}", s.owner, s.kind, s.scope ?: "", if (s.running) "running" else "") })
                others.forEach(::println)
                Vektor.EXIT_OK
            }
            "runs" -> HeadlessVektor.readRecentRuns().ifEmpty { listOf("No runs of main.kts yet") }.forEach(::println).let { Vektor.EXIT_OK }
            "terminate" -> {
                val what = flags.requireWord(0, "<pid>#<id>, <pid>:<name> or <pid>:all") ?: return Vektor.EXIT_USAGE
                if (LiveView.names(what)) return println(LiveView.terminate(what)).let { Vektor.EXIT_OK }
                val n = if (what.equals("all", ignoreCase = true)) HeadlessVektor.terminateAll() else HeadlessVektor.terminate(what)
                println("$n session${if (n == 1) "" else "s"} closed")
                Vektor.EXIT_OK
            }
            else -> null
        }
    }
}

object EnvsCommand : Command("env", "Packages and groups a script uses") {
    override val actions = listOf(
        "env list" to "every env",
        "env new <name>" to "makes an empty env",
        "env use <name>" to "the env main.kts runs in from now on",
        "env show <name>" to "its packages and groups",
    )

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                printTable(listOf("Env", "Packages", "Groups", "Folder"), ScriptEnvironments.names().map { name ->
                    val env = ScriptEnvironments.peek(name)
                    listOf(name, "${env.packages.size} package${if (env.packages.size == 1) "" else "s"}", "${env.groups().size} group${if (env.groups().size == 1) "" else "s"}", env.dir.path)
                })
                Vektor.EXIT_OK
            }
            "new" -> {
                val name = flags.requireWord(0, "the env's name") ?: return Vektor.EXIT_USAGE
                if (name in ScriptEnvironments.names()) return fail("env '$name' exists already")
                // An env is its folder under AMP/env; its lock file comes with the first package sourced into it
                ScriptEnvironments.peek(name).dir.mkdirs()
                println("env '$name' made at ${ScriptEnvironments.peek(name).dir.shown}; environment(SettingsEnv(\"$name\")) in a script sources it, or vektor -e $name")
                Vektor.EXIT_OK
            }
            "use" -> {
                val name = flags.requireWord(0, "the env's name") ?: return Vektor.EXIT_USAGE
                val main = File(AmpFolder.dir, "pluginDir/main.kts")
                val code = if (main.isFile) main.readText() else ""
                main.parentFile.mkdirs()
                main.writeText(EnvPlan.withEnv(code, name))
                println(if (code.isEmpty()) "${main.shown} made: it runs in env '$name'" else "main.kts runs in env '$name' from now on")
                Vektor.EXIT_OK
            }
            "show" -> {
                val name = flags.requireWord(0, "the env's name") ?: return Vektor.EXIT_USAGE
                if (name !in ScriptEnvironments.names()) return fail("No env '$name'; env list names them")
                Output.withInternalShown { ScriptEnvironments.peek(name).print() }
                Vektor.EXIT_OK
            }
            else -> null
        }
    }
}

object TemplatesCommand : Command("template", "Saved scripts") {
    override val actions = listOf(
        "template list" to "every template",
        "template show <name or id>" to "prints its code",
        "template run <name or id> [args]" to "runs it",
        "template export <name or id> --out <folder> [--no-jars] [--platform <names>] [--mlpackage] [--pte]" to "a bundle that runs on its own; platforms: macos-arm64, linux-x64, linux-arm64, windows-x64, all",
        "template new <name> [--description <text>] [--project <project>]" to "opens a new one in your editor",
        "template save --name <name> --path <file> [--description <text>]" to "saves a script as a template; -n and -p for short",
        "template edit <name or id>" to "opens it in your editor",
        "template delete <name or id>" to "deletes it",
    )
    private val nameFlags = setOf("--name", "-n", "--n")
    private val pathFlags = setOf("--path", "-p", "--p")
    override val valued = setOf("--out", "--description", "--project", "--platform") + nameFlags + pathFlags
    override val switches = setOf("--no-jars", "--mlpackage", "--pte")
    override fun passesOn(action: String) = action == "run"

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                Starters.seed()
                val templates = ScriptTemplates.list()
                if (templates.isEmpty()) println("No templates in ${ScriptTemplates.dir().shown}")
                else {
                    // One template two lines: its name with its figures in columns, then the description fitted to the terminal
                    val width = terminalWidth() - 1
                    val running = HeadlessVektor.listSessions().filter { it.kind == "Background template" }.map { it.owner }.toSet()
                    val names = templates.maxOf { it.name.length }.coerceAtMost(width / 2)
                    templates.forEach { t ->
                        val uses = if (t.uses.size > 2) "${t.uses.first()} … (${t.uses.size})" else t.uses.joinToString(", ")
                        val figures = listOfNotNull(
                            lines(t.lines).padStart(LINES), t.env?.let { "env $it" }, uses.takeIf { it.isNotEmpty() }?.let { "opens $it" },
                        ).joinToString("  ")
                        println(Style.accent(t.name.padEnd(names)) + "  " + figures + if (t.name in running) "  " + Style.ok("running") else "")
                        val d = t.description.lines().first()
                        if (d.isNotEmpty()) println(Style.dim("  " + Table.cut(d, width - 2)))
                    }
                    println()
                    println(Style.dim("vektor template show \"<name>\" prints one, run runs it, export makes a bundle of it; a name or its id, as the file in AMP/templates. Running means in this process"))
                }
                Vektor.EXIT_OK
            }
            "show" -> findTemplate(flags)?.let { t -> println(ScriptTemplates.code(t.id).orEmpty()); Vektor.EXIT_OK } ?: Vektor.EXIT_ERROR
            "run" -> findTemplate(flags)?.let { t ->
                ScriptRun.passArguments(flags.words.drop(1))
                ScriptRun.runCode(ScriptTemplates.code(t.id) ?: return fail("The code of template '${t.name}' is gone from AMP/templates"), options.env, t.name)
            } ?: Vektor.EXIT_ERROR
            "export" -> {
                val t = findTemplate(flags) ?: return Vektor.EXIT_ERROR
                val out = flags.valueOf("--out") ?: return failUsage("export needs --out <folder>")
                // Says what goes in and exits with its own code: 0 written, 1 a problem, 2 nothing to export
                val platforms = when (val given = flags.valueOf("--platform")) {
                    null -> when (val asked = askPlatforms()) {
                        null -> { println("Export cancelled."); return Vektor.EXIT_OK }
                        "" -> emptyList()
                        else -> listOf("--platform", asked)
                    }
                    else -> listOf("--platform", given)
                }
                val formats = when {
                    flags.has("--pte") || flags.has("--mlpackage") -> listOf("--pte", "--mlpackage").filter { flags.has(it) }
                    else -> when (val asked = askFormats()) {
                        null -> { println("Export cancelled."); return Vektor.EXIT_OK }
                        else -> asked
                    }
                }
                ExportCommand.main((listOf(t.id, "--out", out) + listOf("--no-jars").filter { flags.has(it) } + platforms + formats).toTypedArray())
                Vektor.EXIT_OK
            }
            "new" -> {
                val name = flags.requireWord(0, "the template's name") ?: return Vektor.EXIT_USAGE
                if (Starters.template(name) != null) return fail("A template '$name' exists already; template edit \"$name\" opens it")
                val project = flags.valueOf("--project")?.let { p -> p.takeIf(ProjectTemplates::exists) ?: return fail("No project '$p'; vektor new $p makes it") }
                val code = (project?.let { "environment(SettingsEnv(\"${ProjectTemplates.env(it)}\"))\n\n" } ?: "") + "log(\"$name: hello\")\n"
                val t = ScriptTemplates.save(name, code, flags.valueOf("--description").orEmpty(), emptyList(), "new")
                project?.let { ProjectTemplates.write(it, ProjectTemplates.ids(it) + t.id) }
                val file = ScriptTemplates.file(t.id)
                val where = project?.let { ", the last of project '$it'" } ?: ""
                when (openInEditor(file)) {
                    false -> println("'${t.name}' made$where: write it in ${file.shown}, then templates run \"${t.name}\"")
                    null -> return fail("The editor didn't finish; '${t.name}' is kept as it left it, at ${file.shown}")
                    true -> {
                        ScriptTemplates.save(t.name, file.readText().ifBlank { code }, t.description, t.tags, t.source)
                        println("'${t.name}' saved$where (${lines(file.readText().trimEnd().lines().size)})")
                    }
                }
                Vektor.EXIT_OK
            }
            "save" -> {
                // By its flag, or as the next of the plain words: save shout shout.kts
                val words = ArrayDeque(flags.words)
                val name = nameFlags.firstNotNullOfOrNull(flags::valueOf) ?: words.removeFirstOrNull() ?: return failUsage("Missing: the template's name, --name shout")
                val file = pathFlags.firstNotNullOfOrNull(flags::valueOf) ?: words.removeFirstOrNull() ?: return failUsage("Missing: the script file to keep, --path shout.kts")
                if (words.isNotEmpty()) return failUsage("One word too many: '${words.first()}'")
                val code = ScriptRun.readScript(file) ?: return Vektor.EXIT_ERROR
                val before = Starters.template(name)
                val t = try {
                    ScriptTemplates.save(name, code, flags.valueOf("--description") ?: before?.description.orEmpty(), before?.tags.orEmpty(), File(file).name)
                } catch (e: IllegalArgumentException) {
                    return fail(e.message ?: "The template can't be saved")
                }
                println("'${t.name}' ${if (before == null) "saved" else "saved again, its id kept"} as ${ScriptTemplates.file(t.id).shown} (${lines(t.lines)}); template run \"${t.name}\" runs it")
                Vektor.EXIT_OK
            }
            "edit" -> {
                val t = findTemplate(flags) ?: return Vektor.EXIT_ERROR
                val file = ScriptTemplates.file(t.id)
                if (!file.isFile) return fail("The code of template '${t.name}' is gone from AMP/templates")
                val editor = editorCommand()
                if (editor == null || System.console() == null) {
                    println(file.shown)
                    return Vektor.EXIT_OK
                }
                val code = runAtTerminal(editor.split(' ').filter { it.isNotEmpty() } + file.path)
                if (code != 0) return fail("$editor left with $code; '${t.name}' is as it was")
                // The entry follows the edit: its line count, what it opens and its env
                ScriptTemplates.save(t.name, file.readText(), t.description, t.tags, t.source)
                println("'${t.name}' edited: ${lines(file.readText().trimEnd().lines().size)}")
                Vektor.EXIT_OK
            }
            "delete" -> {
                val t = findTemplate(flags) ?: return Vektor.EXIT_ERROR
                if (!ScriptTemplates.delete(t.id)) return fail("'${t.name}' is already gone from AMP/templates")
                println("'${t.name}' deleted: ${t.id}.kts and ${t.id}.json left AMP/templates")
                Vektor.EXIT_OK
            }
            else -> null
        }
    }

    /** As wide as "100 lines" */
    private const val LINES = 9
    private fun lines(n: Int) = if (n == 1) "1 line" else "$n lines"

    private fun findTemplate(flags: Flags): ScriptTemplate? {
        val wanted = flags.requireWord(0, "the template's name or id") ?: return null
        return Starters.template(wanted) ?: null.also { System.err.println(Style.error("No template '$wanted'; template list names them")) }
    }

    /**
     * The platforms an export is for, picked at the terminal when --platform isn't given: "" for this machine only (the
     * default, nothing added), a comma list of the platforms picked, "all", or null when the pick is left. Without a
     * terminal it is this machine only, as an export always was.
     */
    /**
     * The extra formats of an export, asked at the terminal: mlpackage and pte, none by default. The pt2 package is always
     * carried for an aoti model. Each format's stability warning is in the footer. Null when the pick is left; without a
     * terminal none are made.
     */
    private fun askFormats(): List<String>? {
        if (System.console() == null) return emptyList()
        val names = listOf("--mlpackage", "--pte")
        val lines = listOf(
            Picker.Line.Row(0, "mlpackage (CoreML, from each model's program)"),
            Picker.Line.Row(1, "pte (ExecuTorch, from each model's program, via pt2Topte)"),
        )
        val chosen = Picker.pick(
            "Which formats besides pt2 (the aoti package, always included)?", lines, taken = emptySet(), several = true,
            status = { rows -> "Formats: pt2" + rows.sorted().joinToString("") { ", " + listOf("mlpackage", "pte")[it] } },
            footer = ExportFormats.warnings(pt2 = true, mlpackage = true, pte = true),
        ) ?: return null
        return chosen.sorted().map { names[it] }
    }

    private fun askPlatforms(): String? {
        if (System.console() == null) return ""
        val names = BundleManifest.PLATFORMS
        fun label(row: Int) = when {
            row == 0 -> "this machine only"
            row == names.size + 1 -> "all (CoreML too, on macOS)"
            names[row - 1] == "macos-arm64" -> "macos-arm64 + CoreML"
            else -> names[row - 1]
        }
        val lines = (0..names.size + 1).map { Picker.Line.Row(it, label(it)) }
        val chosen = Picker.pick(
            "Which platforms is the bundle for?", lines, taken = setOf(0), several = true,
            status = { rows -> "Platforms: ${rows.sorted().joinToString(", ") { label(it) }.ifEmpty { "none" }}" },
            footer = listOf("Choosing macos-arm64 also converts the aoti models to CoreML; this machine only does not."),
        ) ?: return null
        val rows = chosen - 0
        return when {
            rows.isEmpty() -> ""
            names.size + 1 in rows -> "all"
            else -> rows.sorted().joinToString(",") { names[it - 1] }
        }
    }
}

/** The library in the install, for a program that uses it: a Maven repository for a build, a folder of jars without one */
object LibCommand : Command("lib", "Use it from your own program") {
    override val defaultAction = "path"
    override val actions = listOf(
        "lib repo" to "its Maven repository: org.vektor:vektor-runtime:${VektorBuild.version}",
        "lib path" to "the folder of its jars",
        "lib classpath" to "its jars, joined for java -cp",
    )

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        val home = VInterp.home() ?: return fail("This vektor doesn't run from an install, so it has no library to give: install it with vektor/install.sh")
        val lib = File(home, "lib")
        return when (action) {
            "repo" -> println(File(home, "repo").path).let { Vektor.EXIT_OK }
            "path" -> println(lib.path).let { Vektor.EXIT_OK }
            "classpath" -> println(lib.listFiles { f -> f.name.endsWith(".jar") }.orEmpty().sortedBy { it.name }.joinToString(File.pathSeparator) { it.path }).let { Vektor.EXIT_OK }
            else -> null
        }
    }
}
