package org.vektor.cli

import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.runtime.*
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import java.io.File
import java.net.ServerSocket
import kotlin.test.*

/** The functions of the script API, called from scripts as a person writes them */
class ScriptFunctionsTest {
    private val stamp = System.nanoTime()
    @BeforeTest fun start() = testAmp()
    @AfterTest fun stop() { ScriptTemplates.list().filter { "$stamp" in it.name }.forEach { ScriptTemplates.delete(it.id) } }

    private fun script(code: String): Printed = printed { ScriptRun.runCode(code, env = null, name = "-c") }
    private fun lines(code: String): List<String> = script(code).let { assertEquals(Vektor.EXIT_OK, it.code, it.err); it.out.lines().filter(String::isNotBlank) }

    @Test
    fun `a template in the background answers what it is sent`() {
        ScriptTemplates.save("upper $stamp", "while (true) { val t = input() ?: break; output(t.uppercase()) }")
        ScriptTemplates.save("fails $stamp", "throw IllegalStateException(\"broken on purpose\")")
        val said = lines("""
            val job = coroutineTemplate("upper $stamp", listOf("one"))
            log(job.receive(20_000)); job.send("two"); log(job.receive(20_000))
            job.closeInput(); log("ended " + job.await()); log("then " + job.receive())
            val upper by template("upper $stamp")
            log(upper("three")); upper.close()
            log("bad " + coroutineTemplate("fails $stamp").await())
            val stopped = coroutineTemplate("upper $stamp"); stopped.cancel(); log("cancelled " + stopped.await())
            log("left " + templateRuns.cancelAll())
        """.trimIndent())
        for (line in listOf("ONE", "TWO", "ended finished", "then null", "THREE")) assertTrue(line in said, "$line in\n${said.joinToString("\n")}")
        assertTrue(said.any { it.startsWith("bad failed") && "broken on purpose" in it } && said.any { it.startsWith("cancelled cancel") }, said.joinToString("\n"))
    }

    @Test
    fun `errors handled, states kept and work in the background`() {
        val said = lines("""
            log(handleBy({ e -> "caught " + e.message }) { throw IllegalStateException("this") })
            saveState("s$stamp", "{\"a\": 1}"); log("state " + loadState("s$stamp")); log("listed " + ("s$stamp" in listStates()))
            log("none " + loadState("none$stamp"))
            log("job " + ortAsync { 6 * 7 }.await())
            log("block " + ortClosable { "inner" })
            log("shell " + shell("echo out").out)
            log("has " + hasModel("nothing-$stamp"))
            log("check " + checkData(listOf("a" to "x")))
            log("env " + internalEnv().size)
        """.trimIndent())
        for (line in listOf("caught this", "state {\"a\": 1}", "listed true", "none null", "job 42", "block inner", "shell out", "has false", "check false")) assertTrue(line in said, "$line in\n${said.joinToString("\n")}")
        File(AmpFolder.dir, "states/s$stamp.json").delete()
    }

    @Test
    fun `the reports and the lessons of a model`() {
        val name = "scripted-$stamp"
        buildSwitch(name)
        try {
            val said = lines("""
                validateMetrics("$name"); confusionMatrix("$name"); mistakes("$name"); trainingCurves("$name"); metricsHistory("$name"); calibrationChart("$name"); suspects("$name"); metricsChart("$name")
                log("taught " + (teach("$name", "switch it off", "off") != null))
                log("queued " + queue("$name").size)
                log("plan " + planFineTune("$name").ok)
                log("versions " + versions("$name").size)
                log("url " + servingUrl("$name"))
                log("log " + accessLog("$name").size)
            """.trimIndent())
            for (line in listOf("taught true", "queued 1", "versions 1", "url null", "log 0")) assertTrue(line in said, "$line in\n${said.joinToString("\n")}")
        } finally { deleteModule(name) }
    }

    @Test
    fun `adapters kept, changed and forgotten while none runs`() {
        val name = "adapter-$stamp"
        val port = ServerSocket(0).use { it.localPort }
        assertEquals(Vektor.EXIT_ERROR, vektor("adapter use $name m").code)
        assertEquals(Vektor.EXIT_USAGE, vektor("adapter serve $name").code)
        assertEquals(Vektor.EXIT_USAGE, vektor("adapter serve $name m --port 0").code)
        assertEquals(Vektor.EXIT_USAGE, vektor("adapter serve $name m --field x").code)
        assertEquals(Vektor.EXIT_USAGE, vektor("adapter list --nonsense").code)
        assertEquals(Vektor.EXIT_ERROR, vektor("adapter remove $name").code)
        Adapters.save(AdapterSettings(name, "first", port = port))
        assertTrue(vektor("adapter use $name second").out.contains("it starts with 'second' the next time"))
        assertTrue(vektor("adapter list").out.lines().any { name in it && "second" in it && "answering" !in it })
        assertTrue("is forgotten" in vektor("adapter remove $name").out)
        assertEquals(mapOf("a" to "text", "b" to "image"), AdapterCommand.fields("a=text, b=image"))
        assertNull(AdapterCommand.fields("a"))
    }
}
