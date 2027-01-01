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

import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.script.ScriptTemplate
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import java.io.File

/**
 * The templates a project groups: AMP/projects/<name>/templates.txt, one template id a line, in the order they run.
 * `vektor run <project>` runs them one after another in the project's env, then the project's main.kts.
 */
object ProjectTemplates {
    private fun listFile(project: String) = File(Projects.dir(project), "templates.txt")

    fun exists(project: String): Boolean = project.isNotBlank() && !project.contains('/') && project != "." && project != ".." && Projects.dir(project).isDirectory

    fun names(): List<String> = Projects.root.listFiles { f -> f.isDirectory }.orEmpty().map { it.name }.sorted()

    /** The ids in templates.txt, blank lines and # comments left out */
    fun ids(project: String): List<String> = listFile(project).takeIf { it.isFile }?.readLines()
        ?.map { it.substringBefore('#').trim() }?.filter { it.isNotEmpty() }.orEmpty()

    /** The project's templates in their order; an id whose template is gone is null */
    fun templates(project: String): List<Pair<String, ScriptTemplate?>> = ids(project).map { id -> id to ScriptTemplates.find(id) }

    fun write(project: String, ids: List<String>) {
        Projects.dir(project).mkdirs()
        listFile(project).writeText("# The templates of project $project, run in this order by vektor run $project; one template id a line\n" + ids.joinToString("") { "$it\n" })
    }

    /** The project's env: the folder name, as vektor new makes it */
    fun env(project: String): String = project

    /** Whether the project's main.kts holds more than the line vektor new wrote */
    fun ownScript(project: String): File? = Projects.mainScript(project)?.takeIf { it.readText().trim() != Projects.starter(project).trim() }

    /**
     * Runs the project: each template as main.kts in [env] (else the project's), then its main.kts, stopping at the
     * first that fails; then waits for what they started in the background. The exit code: 0 finished, 1 failed.
     */
    fun run(project: String, env: String?): Int {
        val inEnv = env ?: env(project)
        val steps = templates(project).map { (id, t) ->
            val code = t?.let { ScriptTemplates.code(it.id) } ?: return Vektor.EXIT_ERROR.also { System.err.println(Style.error("Project '$project' lists template '$id', and it is gone from AMP/templates")) }
            t.name to code
        } + listOfNotNull(ownScript(project)?.let { "main.kts" to it.readText() })
        if (steps.isEmpty()) {
            System.err.println(Style.error("Project '$project' has no templates yet: vektor project add $project <template>, or vektor template new <name> --project $project"))
            return Vektor.EXIT_ERROR
        }
        for ((i, step) in steps.withIndex()) {
            println(Style.dim("${project}: ${i + 1}/${steps.size} ${step.first}"))
            if (HeadlessVektor.run(EnvPlan.withEnv(step.second, inEnv)) != null) {
                System.err.println(Style.error("Project '$project' stopped: ${step.first} failed"))
                HeadlessVektor.awaitBackground()
                return Vektor.EXIT_ERROR
            }
        }
        val backgroundFailed = HeadlessVektor.awaitBackground()
        Serving.waitWhileListening()
        return if (backgroundFailed) Vektor.EXIT_ERROR else Vektor.EXIT_OK
    }
}

/** The editor the terminal names, $VISUAL or else $EDITOR, one that is empty as good as unset; nano where neither is. Null when that isn't here either */
internal fun editorCommand(env: (String) -> String? = System::getenv): String? =
    listOf("VISUAL", "EDITOR").firstNotNullOfOrNull { env(it)?.takeIf(String::isNotBlank) }
        ?: "nano".takeIf { nano -> env("PATH").orEmpty().split(File.pathSeparator).any { File(it, nano).canExecute() } }

/** Opens [file] in the terminal's editor ([editorCommand]) and waits; false when there is none or no terminal, so the caller prints the path */
internal fun openInEditor(file: File): Boolean? {
    val editor = editorCommand()
    if (editor == null || System.console() == null) return false
    val code = runAtTerminal(editor.split(' ').filter { it.isNotEmpty() } + file.path)
    return if (code == 0) true else null
}

/** Opens [paths] in the terminal's editor ([editorCommand]) and waits; false without one or without a terminal. An editor that failed is an [IllegalStateException] */
internal fun editFiles(paths: List<String>): Boolean {
    val editor = editorCommand()
    if (editor == null || System.console() == null && Repl.currentTerminal == null) return false
    val code = runAtTerminal(editor.split(' ').filter { it.isNotEmpty() } + paths)
    check(code == 0) { "$editor left with $code" }
    return true
}

/** `vektor project`: projects as groups of templates */
object ProjectsCommand : Command("project", "Projects") {
    override val actions = listOf(
        "project list" to "every project",
        "project show <project>" to "its templates, env and folder",
        "project new <project> [template ...]" to "makes one, as vektor new does",
        "project add <project> <template> [template ...]" to "adds templates; --at <n> says where",
        "project remove <project> <template>" to "takes a template out",
        "project run <project> [args]" to "runs it",
        "project edit <project>" to "opens the order in your editor",
    )
    override val valued = setOf("--at")
    override fun passesOn(action: String) = action == "run"

    override fun perform(action: String, flags: Flags, options: Options): Int? {
        return when (action) {
            "list" -> {
                Starters.seed()
                val all = ProjectTemplates.names()
                if (all.isEmpty()) println("No projects in ${Projects.root.shown}; vektor new <name> makes one")
                printTable(listOf("Project", "Env", "Runs"), all.map { p ->
                    val steps = ProjectTemplates.templates(p).map { (id, t) -> t?.name ?: "$id (gone)" } + listOfNotNull("main.kts".takeIf { ProjectTemplates.ownScript(p) != null })
                    listOf(p, ProjectTemplates.env(p), steps.joinToString(", ").ifEmpty { "nothing yet" })
                })
                Vektor.EXIT_OK
            }
            "show" -> {
                val p = project(flags) ?: return Vektor.EXIT_ERROR
                println(Style.accent(p))
                println(Style.dim("  env: ") + ProjectTemplates.env(p))
                println(Style.dim("  folder: ") + Projects.dir(p).shown)
                val ts = ProjectTemplates.templates(p)
                if (ts.isEmpty()) println(Style.dim("  no templates yet: vektor project add $p <template>"))
                ts.forEachIndexed { i, (id, t) ->
                    println("  ${i + 1}. " + (t?.let { Style.accent(it.name) + Style.dim("  ${it.lines} lines" + (it.description.lines().first().takeIf(String::isNotEmpty)?.let { d -> "  $d" } ?: "")) } ?: Style.error("$id: gone from AMP/templates")))
                }
                ProjectTemplates.ownScript(p)?.let { println("  then ${it.shown}") }
                Vektor.EXIT_OK
            }
            "new" -> NewCommand.make(flags.requireWord(0, "the project's name") ?: return Vektor.EXIT_USAGE, flags.words.drop(1))
            "add" -> {
                val p = project(flags) ?: return Vektor.EXIT_ERROR
                if (flags.words.size < 2) return failUsage("Missing: the template to add")
                val found = flags.words.drop(1).map { find(it) ?: return Vektor.EXIT_ERROR }
                val ids = ProjectTemplates.ids(p).toMutableList()
                val at = flags.valueOf("--at")?.let { it.toIntOrNull()?.takeIf { n -> n >= 1 } ?: return failUsage("--at needs a place, 1 or more") }
                // A template already in the project moves to the place asked for; without --at it stays where it is
                val moving = found.map { it.id }.distinct().filter { at != null || it !in ids }
                ids.removeAll(moving)
                ids.addAll(((at ?: (ids.size + 1)) - 1).coerceAtMost(ids.size), moving)
                ProjectTemplates.write(p, ids)
                println("'$p' runs ${ids.size} template${if (ids.size == 1) "" else "s"}: " + ids.joinToString(", ") { id -> ScriptTemplates.find(id)?.name ?: id })
                Vektor.EXIT_OK
            }
            "remove" -> {
                val p = project(flags) ?: return Vektor.EXIT_ERROR
                val wanted = flags.requireWord(1, "the template to take out") ?: return Vektor.EXIT_USAGE
                val ids = ProjectTemplates.ids(p)
                val id = ids.firstOrNull { it == wanted || ScriptTemplates.find(it)?.name.equals(wanted, ignoreCase = true) }
                    ?: return fail("Project '$p' has no template '$wanted'; project show $p lists them")
                ProjectTemplates.write(p, ids - id)
                println("'${ScriptTemplates.find(id)?.name ?: id}' taken out of '$p'; the template is still in AMP/templates")
                Vektor.EXIT_OK
            }
            "run" -> {
                val p = project(flags) ?: return Vektor.EXIT_ERROR
                ScriptRun.passArguments(flags.words.drop(1))
                ProjectTemplates.run(p, options.env)
            }
            "edit" -> {
                val p = project(flags) ?: return Vektor.EXIT_ERROR
                val file = File(Projects.dir(p), "templates.txt")
                if (!file.isFile) ProjectTemplates.write(p, ProjectTemplates.ids(p))
                when (openInEditor(file)) {
                    false -> println(file.shown)
                    null -> return fail("The editor didn't finish; ${file.shown} is as it left it")
                    true -> println("'$p' runs: " + ProjectTemplates.templates(p).joinToString(", ") { (id, t) -> t?.name ?: "$id (gone)" })
                }
                Vektor.EXIT_OK
            }
            else -> null
        }
    }

    private fun project(flags: Flags): String? {
        val p = flags.requireWord(0, "the project's name") ?: return null
        return p.takeIf(ProjectTemplates::exists) ?: null.also { System.err.println(Style.error("No project '$p'; project list names them, vektor new $p makes it")) }
    }

    private fun find(wanted: String): ScriptTemplate? =
        Starters.template(wanted) ?: null.also { System.err.println(Style.error("No template '$wanted'; template list names them, template new $wanted makes it")) }
}
