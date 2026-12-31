package org.example.project

import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** What an earlier version left on a machine is still found, and nothing new goes under the old name */
class FormerNameTest {
    private val home = createTempDirectory("former").toFile()
    @AfterTest fun stop() { home.deleteRecursively() }

    private fun amp(os: String) = appDataAmp(home.path, os) { null }

    @Test
    fun `the AMP folder of an earlier version goes on being used, a new machine gets Vektor's`() {
        val places = mapOf(
            "mac os x" to ("Library/Application Support/Vektor/AMP" to "Library/Application Support/amie pilot/AMP"),
            "windows 11" to ("AppData/Roaming/Vektor/AMP" to "AppData/Roaming/amie pilot/AMP"),
            "linux" to (".local/share/vektor/AMP" to ".local/share/amie-pilot/AMP"),
        )
        for ((os, folders) in places) {
            val (now, before) = folders
            fun shown() = amp(os).path.replace('\\', '/').removePrefix(home.path.replace('\\', '/')).trimStart('/')
            assertEquals(now, shown(), os)
            File(home, before).mkdirs()
            if (!os.startsWith("win") || File.separatorChar == '\\') assertEquals(before, shown(), "$os, with the earlier one there")
            File(home, now).mkdirs()
            assertEquals(now, shown(), "$os, with both")
        }
    }

    @Test
    fun `a setting under the earlier name counts when the new one says nothing`() {
        assertEquals("/a", FormerName.env("AMP_DIR", mapOf("VEKTOR_AMP_DIR" to "/a", "AMIE_AMP_DIR" to "/b")::get))
        assertEquals("/b", FormerName.env("AMP_DIR", mapOf("VEKTOR_AMP_DIR" to " ", "AMIE_AMP_DIR" to "/b")::get))
        assertNull(FormerName.env("AMP_DIR", emptyMap<String, String>()::get))
    }
}
