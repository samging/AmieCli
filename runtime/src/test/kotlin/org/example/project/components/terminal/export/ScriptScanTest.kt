package org.example.project.components.terminal.export

import org.example.project.components.terminal.window.controller.export.*
import kotlin.test.*

/** What a script reaches, read off its text */
class ScriptScanTest {
    private val q = "\"\"\""
    private fun scan(code: String) = ScriptScan.scan(code)

    @Test
    fun theNamesOfTheScriptsCalls() {
        val needs = scan("""
            val name = "intents"
            val m = initMod(name)
            amie.initMod("tools.jar")
            val s = initModOptim("vision")
            group("weather").vote("x")
            groups.create("fresh", listOf("a", "b"))
            packages.fetch("remote.jar")
            coroutineTemplate("nightly")
            modelBuilder("built", readFile(File("rows.csv")))
            relate(data, java.io.File("held.csv")); val other = File("other.csv")
            data.relate(other)
            textsToLabel("intents", File("more.csv"), limit = 5); fineTune("intents", music)
            shell("ls -la"); shellScript(File("run.sh"))
            val key = System.getenv("MY_API_KEY"); System.getProperty("user.name")
            File("notes/today.txt").readText()
        """)
        assertEquals(setOf("intents", "vision", "a", "b"), needs.models)
        assertEquals(setOf("tools.jar", "remote.jar"), needs.packages)
        assertEquals(setOf("weather") to setOf("fresh"), needs.groups to needs.createdGroups)
        assertEquals(setOf("nightly"), needs.templates)
        assertEquals(setOf("built"), needs.builtModels)
        assertEquals(setOf("rows.csv", "held.csv", "other.csv", "more.csv", "run.sh"), needs.files)
        assertEquals(setOf("ls -la", "run.sh"), needs.shellCommands)
        assertEquals(setOf("MY_API_KEY") to setOf("user.name"), needs.envVars to needs.properties)
        assertTrue("notes/today.txt" in needs.literals)
        assertTrue(needs.usesEncoder && needs.usesNetwork && needs.usesQueue && needs.usesTrainingData && !needs.usesNer)
        assertEquals(emptyList(), needs.dynamic)
    }

    @Test
    fun stringsAndCommentsAreNoCalls() {
        val needs = scan("""
            // initMod("commented")
            /* initMod("blocked") /* nested */ initMod("still") */
            log("initMod(\"quoted\")")
            val raw = ${q}initMod("raw")${q}
            val c = '"'; my.initMod("not the api"); val initModel = 1
        """)
        assertEquals(emptySet(), needs.models)
        assertFalse(needs.usesEncoder)
        assertTrue(scan("initMod()").usesNer)
    }

    @Test
    fun aNameTheTextCantTellNeedsALineThatSaysIt() {
        val code = "\n\ninitMod(pick())\ngroup(\"web-\$x\")\nval n = \"web-\" + id\ninitMod(n)"
        val needs = scan(code)
        assertEquals(listOf(Dynamic("model", "initMod(…)", 3), Dynamic("group", "group(…)", 4), Dynamic("model", "initMod(…)", 6)), needs.dynamic)
        val told = scan("// export: model intents\n// export: group web\n// export: file a.csv\n// export: package p.jar\n// export: template t\n$code")
        assertEquals(emptyList(), told.dynamic)
        assertEquals(setOf("intents"), told.models)
        assertEquals(listOf(setOf("web"), setOf("a.csv"), setOf("p.jar"), setOf("t")), listOf(told.groups, told.files, told.packages, told.templates))
    }

    @Test
    fun secretsAndWhatABundleDoesntCarry() {
        // Put together here, so no scanner takes this file for one holding a key
        val shaped = "sk-" + "a1".repeat(12)
        val needs = scan("val password = \"hunter2\"\nlog(\"$shaped\")\nval apiKey = \"\"\nval token = \"\$ENV:TOKEN\"\nimport org.jetbrains.compose.ui.Modifier\nimport java.io.File\nimportModelTensorflow(\"x\")")
        assertEquals(listOf(1, 2), needs.secretLines)
        assertEquals(2, needs.unsupported.size)
        assertTrue("Compose" in needs.unsupported[1] || "Compose" in needs.unsupported[0])
        assertTrue(ScriptScan.looksSecret("GITHUB_API_KEY") && ScriptScan.looksSecret("db_password") && !ScriptScan.looksSecret("HOME"))
    }

    @Test
    fun whatATemplateReachesIsAdded() {
        val both = scan("initMod(\"a\")").plus(scan("initMod(\"b\"); initMod(pick()); packages.available()"), "nightly")
        assertEquals(setOf("a", "b"), both.models)
        assertEquals("initMod(…) in template 'nightly'", both.dynamic.single().call)
        assertTrue(both.usesNetwork)
    }
}
