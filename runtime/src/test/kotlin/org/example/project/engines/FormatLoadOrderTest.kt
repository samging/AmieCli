package org.example.project.engines

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals

/** Whichever model format a process touches first, the list of them holds every one: a script's first importModel() is that */
class FormatLoadOrderTest {
    @Test
    fun `a format touched before the list of them is in it`() {
        val java = File(System.getProperty("java.home"), "bin/java").path
        val asked = listOf("ONNX", "TORCHSCRIPT", "TENSORFLOW", "COREML", "SAFETENSORS", "Companion").map { first ->
            first to ProcessBuilder(java, "-cp", System.getProperty("java.class.path"), FirstFormat::class.java.name, first).redirectErrorStream(true).start()
        }
        asked.forEach { (first, process) -> assertEquals("6", process.inputStream.bufferedReader().readText().trim(), "$first first") }
    }
}

object FirstFormat {
    @JvmStatic
    fun main(args: Array<String>) {
        val type = "org.example.project.components.terminal.window.controller.modelLoaders.imported.ModelFormat"
        Class.forName("$type$${args[0]}")
        val companion = Class.forName(type).getField("Companion").get(null)
        println((companion.javaClass.getMethod("getSupportedFormats").invoke(companion) as List<*>).filterNotNull().size)
    }
}
