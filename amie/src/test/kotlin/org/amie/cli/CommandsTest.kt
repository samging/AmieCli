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
            for (option in listOf("--nonsense", "--nonsense=1", "-n")) amie("$command list $option").fails("Unknown option ${option.substringBefore('=')} for $command list", Amie.EXIT_USAGE)
            assertEquals(Amie.EXIT_USAGE, amie(command).code)
        }
    }

    /** What a help names is taken, and what the code reads is named: a new option is refused until its command has it */
    @Test
    fun `the options of the help are the ones taken`() {
        val option = Regex("--[a-z][a-z-]+")
        for (command in Commands.all) {
            val told = command.actions.flatMap { (usage, what) -> option.findAll("$usage $what").map { it.value } }.toSet() - "--help"
            assertEquals(emptySet(), told - command.valued - command.switches, command.name)
            assertEquals(emptySet(), command.valued.intersect(command.switches), command.name)
        }
    }

    @Test
    fun `a mistyped option is refused before anything is done`() {
        ScriptTemplates.save("args $stamp", "log(\"given \" + System.getProperty(\"amie.args\"))")
        amie("env new $env --nw").fails("Unknown option --nw for env new", Amie.EXIT_USAGE)
        assertFalse(env in ScriptEnvironments.names())
        amie("model graph x --no-opne").fails("Unknown option --no-opne for model graph", Amie.EXIT_USAGE)
        amie("adapter list --nonsense").fails("Unknown option --nonsense for adapter list", Amie.EXIT_USAGE)
        amie("onnx merge a b --forse").fails("Unknown option --forse for onnx merge", Amie.EXIT_USAGE)
        amie("model graph x --port").fails("--port needs a value", Amie.EXIT_USAGE)
        amie("model graph x --no-open=1").fails("--no-open takes no value", Amie.EXIT_USAGE)
        // One of amie's own, in the wrong place: it says where it goes
        amie("model list --amp /tmp").fails("it goes before the command: amie --amp ... model", Amie.EXIT_USAGE)
        amie("model list -h").ok("usage: amie model")
        // What a script is given is the script's
        amie("template run \"args $stamp\" one --its-own -x").ok("given one\n--its-own\n-x")
        amie("template run --mine \"args $stamp\"").fails("Unknown option --mine", Amie.EXIT_USAGE)
    }

    /** The export itself ends the process with its own code, so here is only what it is given */
    @Test
    fun `the systems of an export are read as its value`() {
        val flags = Flags(listOf("t", "--platform", "linux-x64", "--pte"), TemplatesCommand.valued, TemplatesCommand.switches)
        assertEquals(listOf("t"), flags.words)
        assertEquals("linux-x64", flags.valueOf("--platform"))
        assertTrue(flags.has("--pte") && flags.problem == null)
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

    /** What the record says is all that is needed: the graph itself is opened by group check alone */
    @Test
    fun `a merged graph is imported, described, renamed and removed`() {
        val out = File(AmpFolder.dir, "out-$stamp/both-$stamp.onnx").apply { parentFile.mkdirs(); writeText("graph $stamp") }
        try {
            amie("group import $out").fails("has no record of a merge")
            File(out.path.removeSuffix(".onnx") + ".json").writeText("""{"merged":{"file":"${out.name}","sha256":"$stamp","how":"parallel","nodes":7},"models":{"a":{"file":"/m/a.onnx","sha256":"abc","inputs":{"x":{"name":"x"}},"outputs":{"y":{"name":"y"}}},"b":{"file":"/m/b.onnx"}}}""")
            amie("group import $out").ok("'both-$stamp' is among the models")
            amie("model list").ok("both-$stamp", "merged from a, b")
            amie("group info both-$stamp").ok("2 models merged side by side", "a: /m/a.onnx (gone)", "input x: x")
            amie("group check both-$stamp --offline").fails("things wrong")
            amie("group rename both-$stamp pair-$stamp").ok("'pair-$stamp' now")
            amie("group info both-$stamp").fails("No merged graph")
            amie("group remove pair-$stamp a").fails("can't be taken out")
            amie("group remove pair-$stamp").ok("removed; the models it was made from stay")
            amie("group check pair-$stamp").fails("No merged graph")
            assertTrue(out.isFile)
        } finally {
            out.parentFile.deleteRecursively()
        }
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
