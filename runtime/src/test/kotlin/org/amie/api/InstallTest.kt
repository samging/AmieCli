package org.amie.api

import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** Which install a jar of the library belongs to: its lib folder and its Maven repository, and nowhere else */
class InstallTest {
    private val root = createTempDirectory("install").toFile()
    @AfterTest fun stop() { root.deleteRecursively() }

    private fun file(path: String) = File(root, path).also { it.parentFile.mkdirs(); it.writeText("") }

    @Test
    fun `lib and repo are the install's, a copy and a folder without the command are not`() {
        file("amie/bin/vektor")
        val home = File(root, "amie")
        assertEquals(home, VInterp.installOf(file("amie/lib/runtime-1.2.0.jar")))
        assertEquals(home, VInterp.installOf(file("amie/repo/org/amie/amie-runtime/1.2.0/amie-runtime-1.2.0.jar")))
        assertNull(VInterp.installOf(file("copied/lib/runtime-1.2.0.jar")))
        assertNull(VInterp.installOf(file(".m2/repository/org/amie/amie-runtime/1.2.0/amie-runtime-1.2.0.jar")))
        assertNull(VInterp.installOf(File(root, "amie/lib/gone.jar")))
        assertNull(VInterp.installOf(File(root, "amie/lib")))
    }

    @Test
    fun `an install from when the command was amie is one too`() {
        file("old/bin/amie")
        assertEquals(File(root, "old"), VInterp.installOf(file("old/lib/runtime-1.2.0.jar")))
    }

    /** What amie/jdk.sh makes JAVA_HOME of a java that prints [lines] for its version; empty when it takes another */
    private fun jdkFor(vararg lines: String): String {
        val java = file("jdk/bin/java").also { it.writeText("#!/bin/sh\ncat >&2 <<'END'\n${lines.joinToString("\n")}\nEND\n"); it.setExecutable(true) }
        val script = generateSequence(File("").absoluteFile) { it.parentFile }.map { File(it, "amie/jdk.sh") }.first { it.isFile }
        val home = java.parentFile.parentFile
        val process = ProcessBuilder("sh", "-c", ". \"\$1\"; echo \"\$JAVA_HOME\"", "sh", script.path).redirectError(ProcessBuilder.Redirect.DISCARD)
        process.environment()["AMIE_JAVA_HOME"] = home.path
        val found = process.start().inputStream.bufferedReader().readText().trim()
        return if (found == home.path) "taken" else ""
    }

    @Test
    fun `a JDK 25 is found also when java first says which options it picked up`() {
        if (System.getProperty("os.name").startsWith("Windows")) return
        val version = "openjdk version \"25.0.2\" 2026-01-20"
        assertEquals("taken", jdkFor(version))
        assertEquals("taken", jdkFor("Picked up JAVA_TOOL_OPTIONS: -Dfile.encoding=UTF-8", version))
        assertEquals("taken", jdkFor("java version \"25\" 2025-09-16 LTS"))
        assertEquals("", jdkFor("openjdk version \"21.0.5\" 2024-10-15"))
        assertEquals("", jdkFor("Picked up JAVA_TOOL_OPTIONS: -Da=25", "openjdk version \"27.0.1\" 2026-11-17"))
    }
}
