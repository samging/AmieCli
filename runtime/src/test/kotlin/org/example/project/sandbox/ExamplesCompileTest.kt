package org.example.project.sandbox

import org.example.project.components.terminal.window.controller.export.CompiledScripts
import org.example.project.components.terminal.window.controller.export.ExportFailed
import org.example.project.components.terminal.window.controller.sandbox.SandboxExamples
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/** Every starter and every numbered script of the learn book compiles as a Run compiles it, so none goes stale; none is run */
class ExamplesCompileTest {
    private val classPath = System.getProperty("java.class.path").split(File.pathSeparator).map(::File)

    private fun compiles(scripts: Map<String, String>) {
        val failed = scripts.entries.toList().parallelStream().map { (title, code) ->
            try {
                CompiledScripts.compile(code, "main.kts", classPath)
                ""
            } catch (e: ExportFailed) {
                "$title: ${e.problems.joinToString("; ")}"
            }
        }.toList().filter { it.isNotEmpty() }
        assertEquals("", failed.joinToString("\n"))
    }

    @Test
    fun `the starters compile`() = compiles(SandboxExamples.all.associate { it.title to it.code })

    /** The style of the docs: a function that is one scope, fun ask(…) = ortClosable { … }, and val label by ortClosable { … } everywhere else */
    @Test
    fun `an ort block is a function or is taken by delegation`() {
        val block = Regex("""\bort(?:Closable|Static|Required|Limited|Bounded|Async)\b *(?:\([^()\n]*\))?(?:\.lazy)? *\{""")
        val delegated = Regex("""\bfun (?:<\w+> )?\w+\(.*\)(?:: [\w<>?, ]+)? = $|\bval \w+(?:: [\w<>?, ]+)? by (?:[\w.]+(?:\(\))?\.)?$""")
        val texts = SandboxExamples.all.associate { it.title to it.code } +
            listOf("README.md", "vektor/README.md", "vektor/learn/index.html").associateWith { File("../$it").readText().replace("&quot;", "\"") }
        val others = texts.flatMap { (name, text) ->
            text.lines().withIndex().flatMap { (i, line) -> block.findAll(line).filterNot { delegated.containsMatchIn(line.take(it.range.first)) }.map { "$name:${i + 1}: ${line.trim()}" } }
        }
        assertEquals("", others.joinToString("\n"))
    }

    /** The name the program had before is only in its repositories' addresses */
    @Test
    fun `the docs call the program Vektor`() {
        val texts = SandboxExamples.all.associate { it.title to it.code } + listOf("README.md", "vektor/README.md", "vektor/learn/index.html").associateWith { File("../$it").readText() }
        val others = texts.flatMap { (name, text) ->
            text.lines().withIndex().filter { (_, line) -> line.replace(Regex("Amie(?:Cli|Conversion)\\b|samging/amie-packages"), "").contains("amie", ignoreCase = true) }.map { "$name:${it.index + 1}: ${it.value.trim()}" }
        }
        assertEquals("", others.joinToString("\n"))
    }

    @Test
    fun `the scripts of the learn book compile`() {
        val book = File("../vektor/learn/index.html").readText()
        val scripts = Regex("""<h4 id="style-script-\d+">(.*?)</h4>\s*<pre>(.*?)</pre>""", RegexOption.DOT_MATCHES_ALL).findAll(book)
            .associate { it.groupValues[1] to it.groupValues[2].replace("&quot;", "\"").replace("&#x27;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&") }
        assertTrue(scripts.size >= 8, "${scripts.keys}")
        compiles(scripts)
    }
}
