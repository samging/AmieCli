package org.vektor.cli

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

    private fun Printed.ok(vararg parts: String) = also { assertEquals(Vektor.EXIT_OK, code, err); parts.forEach { p -> assertTrue(p in out, "$p in\n$out") } }
    private fun Printed.fails(part: String, exit: Int = Vektor.EXIT_ERROR) = also { assertEquals(exit, code, out); assertTrue(part in err, "$part in\n$err") }

    @Test
    fun `every command prints its help and refuses what it doesn't know`() {
        for (command in Commands.all) {
            val help = printed { command.run(listOf("--help"), Options()) }.ok("usage: vektor", command.actions.first().first.substringBefore(' '))
            assertTrue(help.out.lines().all { it.length < 200 })
        }
        for (command in listOf("model", "group", "env", "session")) {
            vektor("$command nonsense").fails("No action 'nonsense' for $command", Vektor.EXIT_USAGE)
            for (option in listOf("--nonsense", "--nonsense=1", "-n")) vektor("$command list $option").fails("Unknown option ${option.substringBefore('=')} for $command list", Vektor.EXIT_USAGE)
            assertEquals(Vektor.EXIT_USAGE, vektor(command).code)
        }
    }

    /** What a help names is taken, and what the code reads is named: a new option is refused until its command has it */
    @Test
    fun `the options of the help are the ones taken`() {
        val option = Regex("--[a-z][A-Za-z-]+")
        for (command in Commands.all) {
            val told = command.actions.flatMap { (usage, what) -> option.findAll("$usage $what").map { it.value } }.toSet() - "--help"
            assertEquals(emptySet(), told - command.valued - command.switches, command.name)
            assertEquals(emptySet(), command.valued.intersect(command.switches), command.name)
        }
    }

    @Test
    fun `a mistyped option is refused before anything is done`() {
        ScriptTemplates.save("args $stamp", "log(\"given \" + System.getProperty(\"vektor.args\"))")
        vektor("env new $env --nw").fails("Unknown option --nw for env new", Vektor.EXIT_USAGE)
        assertFalse(env in ScriptEnvironments.names())
        vektor("model graph x --no-opne").fails("Unknown option --no-opne for model graph", Vektor.EXIT_USAGE)
        vektor("adapter list --nonsense").fails("Unknown option --nonsense for adapter list", Vektor.EXIT_USAGE)
        vektor("onnx merge a b --forse").fails("Unknown option --forse for onnx merge", Vektor.EXIT_USAGE)
        vektor("model graph x --port").fails("--port needs a value", Vektor.EXIT_USAGE)
        vektor("model graph x --no-open=1").fails("--no-open takes no value", Vektor.EXIT_USAGE)
        // One of vektor's own, in the wrong place: it says where it goes
        vektor("model list --amp /tmp").fails("it goes before the command: vektor --amp ... model", Vektor.EXIT_USAGE)
        vektor("model list -h").ok("usage: vektor model")
        // What a script is given is the script's
        vektor("template run \"args $stamp\" one --its-own -x").ok("given one\n--its-own\n-x")
        vektor("template run --mine \"args $stamp\"").fails("Unknown option --mine", Vektor.EXIT_USAGE)
    }

    @Test
    fun `a template is saved by its flags or by the order of the words`() {
        val file = File.createTempFile("said", ".kts").apply { writeText("log(1)\n"); deleteOnExit() }
        for ((i, line) in listOf("--name %s --path %s", "-n %s -p %s", "--n %s --p %s", "--path=%2\$s --name=%1\$s", "%s %s", "%2\$s --name %1\$s").withIndex()) {
            val name = "flags$i-$stamp"
            vektor("template save " + line.format(name, file.path)).ok("'$name' saved")
            vektor("template show $name").ok("log(1)")
            vektor("template delete $name")
        }
        vektor("template save --path ${file.path}").fails("Missing: the template's name", Vektor.EXIT_USAGE)
        vektor("template save --name x-$stamp").fails("Missing: the script file", Vektor.EXIT_USAGE)
        vektor("template save a ${file.path} b").fails("One word too many: 'b'", Vektor.EXIT_USAGE)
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
        vektor("model list").ok(model, "intent", "off, on")
        vektor("model info $model").ok("$model: an intent model", "labels: off, on", "data: switch.csv", "last validation: accuracy", "version: 1")
        vektor("model validate $model").ok("metrics '$model'")
        vektor("model metric $model").ok("\"runs\"")
        val last = vektor("model metric $model --last").ok("\"accuracy\"")
        assertFalse("\"runs\"" in last.out)
        assertTrue(File(vektor("model metric $model --file").ok().out.trim()).isFile)
        vektor("model remove $model").ok("removed")
        assertFalse(moduleExists(model))
        for (action in listOf("info", "remove", "check")) vektor("model $action $model").fails("No model '$model'")
        for (action in listOf("validate", "metric", "serve")) vektor("model $action $model").fails("No built model '$model'")
        for (action in listOf("info", "remove", "check", "validate", "metric", "serve", "graph", "build")) vektor("model $action").fails("Missing: ", Vektor.EXIT_USAGE)
        vektor("model build none.csv").fails("No file none.csv")
        vektor("model check x.jar").fails("is a package jar")
    }

    @Test
    fun `a group is made, listed and emptied`() {
        buildSwitch(model)
        vektor("group add $group $model").ok("'$group' in env 'default' holds $model")
        vektor("group list").ok(group, model)
        vektor("env list").ok("1 group")
        vektor("model info $model").ok("groups: $group")
        vektor("group remove $group $model").ok("'$model' taken out of '$group'")
        vektor("group remove $group").ok("removed from env 'default'")
        vektor("group remove $group").fails("No group '$group'")
        vektor("group open $group").fails("No group '$group'")
        vektor("group add $group").fails("add needs the models", Vektor.EXIT_USAGE)
        vektor("group add $group no-such-model").fails("no-such-model")
    }

    /** What the record says is all that is needed: the graph itself is opened by group check alone */
    @Test
    fun `a merged graph is imported, described, renamed and removed`() {
        val out = File(AmpFolder.dir, "out-$stamp/both-$stamp.onnx").apply { parentFile.mkdirs(); writeText("graph $stamp") }
        try {
            vektor("group import $out").fails("has no record of a merge")
            File(out.path.removeSuffix(".onnx") + ".json").writeText("""{"merged":{"file":"${out.name}","sha256":"$stamp","how":"parallel","nodes":7},"models":{"a":{"file":"/m/a.onnx","sha256":"abc","inputs":{"x":{"name":"x"}},"outputs":{"y":{"name":"y"}}},"b":{"file":"/m/b.onnx"}}}""")
            vektor("group import $out").ok("'both-$stamp' is among the models")
            vektor("model list").ok("both-$stamp", "merged from a, b")
            vektor("group info both-$stamp").ok("2 models merged side by side", "a: ${File("/m/a.onnx")} (gone)", "input x: x")
            vektor("group json both-$stamp").ok("\"merged\": {", "\"sha256\": \"$stamp\"", "\"debugParams\": { \"one\": [] }")
            vektor("group json both-$stamp b").ok("\"b\": {", "\"checkRules\": {}")
            vektor("group debug --on both-$stamp").fails("group json \"both-$stamp\" --edit")
            // No terminal here: the record is filled in and its place said
            val record = File(AmpFolder.dir, "models/onnx/both-$stamp/both-$stamp.json")
            vektor("group json both-$stamp --edit").ok(record.path)
            assertEquals(2, Regex("debugParams").findAll(record.readText()).count())
            val whole = record.readText()
            record.writeText("{ broken")
            vektor("group json both-$stamp").fails("can't be read")
            vektor("group json both-$stamp --edit").ok(record.path)
            assertEquals("{ broken", record.readText(), "left for its owner to put right")
            record.writeText(whole)
            vektor("group json both-$stamp c").fails("has no model 'c', only a, b")
            vektor("group check both-$stamp --offline").fails("things wrong")
            vektor("group debug --on both-$stamp").fails("a: ")
            vektor("group debug both-$stamp").fails("with --on both-$stamp", Vektor.EXIT_USAGE)
            vektor("group rename both-$stamp pair-$stamp").ok("'pair-$stamp' now")
            vektor("group info both-$stamp").fails("No merged graph")
            vektor("group remove pair-$stamp a").fails("can't be taken out")
            vektor("group remove pair-$stamp").ok("removed; the models it was made from stay")
            vektor("group check pair-$stamp").fails("No merged graph")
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
        vektor("group open $group --env $env hello").fails("has no model that opens ($model-b)")
        vektor("group open $group hello").fails("has no model that opens ($model)")
    }

    @Test
    fun `an env is made, shown and used`() {
        vektor("env new $env").ok("env '$env' made")
        vektor("env new $env").fails("exists already")
        vektor("env list").ok(env, "0 packages")
        vektor("env show $env").ok("env '$env'", "model groups (0)")
        vektor("env show none-$stamp").fails("No env")
        val main = File(AmpFolder.dir, "pluginDir/main.kts")
        val before = main.takeIf { it.isFile }?.readText()
        try {
            main.delete()
            vektor("env use $env").ok("made: it runs in env '$env'")
            assertTrue("SettingsEnv(\"$env\")" in main.readText())
            vektor("env use default").ok("main.kts runs in env 'default' from now on")
        } finally { if (before != null) main.writeText(before) else main.delete() }
    }

    @Test
    fun `a project groups templates`() {
        ScriptTemplates.save("first $stamp", "log(1)")
        vektor("new $env \"first $stamp\"").ok("project '$env' made", "with 1 template")
        assertTrue(Projects.mainScript(env)!!.readText().contains("SettingsEnv(\"$env\")"))
        vektor("project list").ok(env)
        vektor("new $env").fails("exists already")
        vektor("new a/b").fails("letters, digits")
        vektor("new ${env}x \"none $stamp\"").fails("No template")
        vektor("template list").ok("first $stamp")
        vektor("template show \"first $stamp\"").ok("log(1)")
    }

    @Test
    fun `the starters and the sessions`() {
        val title = Starters.inGroup(Starters.groups.first()).first().title
        vektor("example list").ok(title)
        vektor("example").ok(title)
        vektor("example \"$title\"").ok(Starters.find(title)!!.code.lines().first())
        vektor("example nothing-like-it").fails("No starter")
        vektor("session list").ok(); vektor("session runs").ok()
        vektor("session terminate nobody-$stamp").ok("0 sessions closed")
        vektor("package list").ok()
        vektor("package add none.txt").fails("No file none.txt")
        vektor("package info none.txt").fails("No package")
        vektor("package test none.txt").let { assertEquals(Vektor.EXIT_ERROR, it.code) }
        assertEquals(listOf("[]", "a", "b c", "d'e", ""), CommandLine.split("[] a 'b c' \"d'e\" \"\""))
    }
}
