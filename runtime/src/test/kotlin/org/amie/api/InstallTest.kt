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
}
