package org.amie.cli

import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import java.io.File
import kotlin.test.*

/** The commands as the shell runs them: what each prints, its exit code, and what is left in the AMP folder */
class CommandsTest {
    private val stamp = System.nanoTime()
    private val model = "switch-$stamp"
    private val group = "g-$stamp"
    private val env = "env-$stamp"

    @BeforeTest fun start() = testAmp()

    @AfterTest fun stop() {
        listOf("default", env).forEach { ModelGroups.delete(group, it) }
        listOf(model, "$model-b").forEach { if (moduleExists(it)) deleteModule(it) }
        ScriptEnvironments.peek(env).dir.deleteRecursively()
        Projects.dir(env).deleteRecursively()
        ScriptTemplates.list().filter { "$stamp" in it.name }.forEach { ScriptTemplates.delete(it.id) }
    }

    private fun Printed.ok(vararg parts: String) = also { assertEquals(Amie.EXIT_OK, code, err); parts.forEach { p -> assertTrue(p in out, "$p in\n$out") } }
    private fun Printed.fails(part: String, exit: Int = Amie.EXIT_ERROR) = also { assertEquals(exit, code, out); assertTrue(part in err, "$part in\n$err") }

    @Test
    fun `every command prints its help and refuses what it doesn't know`() {
        for (command in Commands.all) {
            val help = printed { command.run(listOf("--help"), Options()) }.ok("usage: amie", command.actions.first().first.substringBefore(' '))
            assertTrue(help.out.lines().all { it.length < 200 })
        }
        for (command in listOf("model", "group", "env", "session")) {
            amie("$command nonsense").fails("No action 'nonsense' for $command", Amie.EXIT_USAGE)
            amie("$command list --nonsense=1").fails("Unknown option --nonsense", Amie.EXIT_USAGE)
            assertEquals(Amie.EXIT_USAGE, amie(command).code)
        }
    }

    @Test
    fun `a model is listed, described, measured and removed`() {
        buildSwitch(model)
        amie("model list").ok(model, "intent", "off, on")
        amie("model info $model").ok("$model: an intent model", "labels: off, on", "data: switch.csv", "last validation: accuracy", "version: 1")
        amie("model validate $model").ok("metrics '$model'")
        amie("model metric $model").ok("\"runs\"")
        val last = amie("model metric $model --last").ok("\"accuracy\"")
        assertFalse("\"runs\"" in last.out)
        assertTrue(File(amie("model metric $model --file").ok().out.trim()).isFile)
        amie("model remove $model").ok("removed")
        assertFalse(moduleExists(model))
        for (action in listOf("info", "remove", "check")) amie("model $action $model").fails("No model '$model'")
        for (action in listOf("validate", "metric", "serve")) amie("model $action $model").fails("No built model '$model'")
        for (action in listOf("info", "remove", "check", "validate", "metric", "serve", "graph", "build")) amie("model $action").fails("Missing: ", Amie.EXIT_USAGE)
        amie("model build none.csv").fails("No file none.csv")
        amie("model check x.jar").fails("is a package jar")
    }

    @Test
    fun `a group is made, listed and emptied`() {
        buildSwitch(model)
        amie("group add $group $model").ok("'$group' in env 'default' holds $model")
        amie("group list").ok(group, model)
        amie("env list").ok("1 group")
        amie("model info $model").ok("groups: $group")
        amie("group remove $group $model").ok("'$model' taken out of '$group'")
        amie("group remove $group").ok("removed from env 'default'")
        amie("group remove $group").fails("No group '$group'")
        amie("group open $group").fails("No group '$group'")
        amie("group add $group").fails("add needs the models", Amie.EXIT_USAGE)
        amie("group add $group no-such-model").fails("no-such-model")
    }

    /** One name in two envs: --env says which one is opened */
    @Test
    fun `group open asks the group of the env it is given`() {
        buildSwitch(model); buildSwitch("$model-b")
        ModelGroups.create(group, listOf(model), "default")
        ModelGroups.create(group, listOf("$model-b"), env)
        // Their folders gone, neither opens: what is said names the models that were tried
        listOf(model, "$model-b").forEach { moduleDir(it).deleteRecursively() }
        amie("group open $group --env $env hello").fails("has no model that opens ($model-b)")
        amie("group open $group hello").fails("has no model that opens ($model)")
    }

    @Test
    fun `an env is made, shown and used`() {
        amie("env new $env").ok("env '$env' made")
        amie("env new $env").fails("exists already")
        amie("env list").ok(env, "0 packages")
        amie("env show $env").ok("env '$env'", "model groups (0)")
        amie("env show none-$stamp").fails("No env")
        val main = File(AmpFolder.dir, "pluginDir/main.kts")
        val before = main.takeIf { it.isFile }?.readText()
        try {
            main.delete()
            amie("env use $env").ok("made: it runs in env '$env'")
            assertTrue("SettingsEnv(\"$env\")" in main.readText())
            amie("env use default").ok("main.kts runs in env 'default' from now on")
        } finally { if (before != null) main.writeText(before) else main.delete() }
    }

    @Test
    fun `a project groups templates`() {
        ScriptTemplates.save("first $stamp", "log(1)")
        amie("new $env \"first $stamp\"").ok("project '$env' made", "with 1 template")
        assertTrue(Projects.mainScript(env)!!.readText().contains("SettingsEnv(\"$env\")"))
        amie("project list").ok(env)
        amie("new $env").fails("exists already")
        amie("new a/b").fails("letters, digits")
        amie("new ${env}x \"none $stamp\"").fails("No template")
        amie("template list").ok("first $stamp")
        amie("template show \"first $stamp\"").ok("log(1)")
    }

    @Test
    fun `the starters and the sessions`() {
        val title = Starters.inGroup(Starters.groups.first()).first().title
        amie("example list").ok(title)
        amie("example").ok(title)
        amie("example \"$title\"").ok(Starters.find(title)!!.code.lines().first())
        amie("example nothing-like-it").fails("No starter")
        amie("session list").ok(); amie("session runs").ok()
        amie("session terminate nobody-$stamp").ok("0 sessions closed")
        amie("package list").ok()
        amie("package add none.txt").fails("No file none.txt")
        amie("package info none.txt").fails("No package")
        amie("package test none.txt").let { assertEquals(Amie.EXIT_ERROR, it.code) }
        assertEquals(listOf("[]", "a", "b c", "d'e", ""), CommandLine.split("[] a 'b c' \"d'e\" \"\""))
    }
}
