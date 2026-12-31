package org.vektor.cli

import java.io.File
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** A package with a run and a close, put into a jar by the test */
class EchoPackage {
    fun run(text: String): List<String> = listOf(text)
    fun close() = Unit
}

/** `vektor package`: a jar added, described, tested and its config files filled in */
class PackageConfigTest {
    private val stem = "echo-${System.nanoTime()}"
    private val jar = "$stem.jar"
    private val twin = "$stem-b.jar"
    private val temp = kotlin.io.path.createTempDirectory("package").toFile()
    private val pluginDir get() = File(AmpFolder.dir, "pluginDir")

    @BeforeTest fun start() {
        testAmp()
        for (name in listOf(jar, twin)) {
            File(temp, name).let { file ->
                JarOutputStream(file.outputStream()).use { out ->
                    val path = EchoPackage::class.java.name.replace('.', '/') + ".class"
                    out.putNextEntry(ZipEntry(path)); out.write(EchoPackage::class.java.classLoader.getResourceAsStream(path)!!.readBytes()); out.closeEntry()
                    out.putNextEntry(ZipEntry("META-INF/vektor/package.json"))
                    out.write("""{"name": "Echo", "version": "2.0", "description": "says it again", "config": [{"file": "shared-$stem.properties", "required": false, "template": "# where it is\nplace=\n# from the console\nclient_secret=\n"}, {"file": "credentials.json", "required": false}]}""".toByteArray())
                    out.closeEntry()
                }
            }
            assertEquals(Vektor.EXIT_OK, vektor("package add '${File(temp, name).path}'").code)
        }
    }

    @AfterTest fun stop() {
        pluginDir.listFiles { f -> f.name.startsWith(stem) }?.forEach { it.delete() }
        File(pluginDir, "config").listFiles { f -> f.name.startsWith(stem) }?.forEach { it.deleteRecursively() }
        temp.deleteRecursively()
    }

    private fun config(name: String) = File(pluginDir, "config/${name.removeSuffix(".jar")}/shared-$stem.properties").readText()

    @Test
    fun `an added jar is listed, described and tested`() {
        vektor("package list").let { assertTrue(jar in it.out && "says it again" in it.out, it.out) }
        vektor("package info $jar").let { assertEquals(Vektor.EXIT_OK, it.code, it.err); assertTrue("2.0" in it.out && "EchoPackage" in it.out, it.out) }
        vektor("package test $jar").let { assertEquals(Vektor.EXIT_OK, it.code, it.err) }
    }

    @Test
    fun `its keys are set, for it alone and for every jar with the file`() {
        assertTrue(jar in vektor("package config").out)
        val shown = vektor("package config $jar")
        assertTrue("place" in shown.out && "where it is" in shown.out, shown.out)
        vektor("package config $jar place=here client_secret=s3cret").let { assertEquals(Vektor.EXIT_OK, it.code, it.err) }
        assertTrue("place=here" in config(jar) && "client_secret=s3cret" in config(jar))
        assertFalse("s3cret" in vektor("package config $jar").out, "a secret isn't shown")
        assertNotEquals(Vektor.EXIT_OK, vektor("package config $jar nokey=1").code)
        assertFalse("nokey" in config(jar))
        assertEquals(Vektor.EXIT_OK, vektor("package config $jar nokey=1 --add").code)
        assertTrue("nokey=1" in config(jar))
        assertEquals(Vektor.EXIT_OK, vektor("package config $jar place=both --all-jars").code)
        assertTrue("place=both" in config(jar) && "place=both" in config(twin))
    }

    @Test
    fun `a file is copied in`() {
        val from = File(temp, "mine.json").apply { writeText("{}") }
        vektor("package config $jar --file credentials.json --from '${from.path}'").let { assertEquals(Vektor.EXIT_OK, it.code, it.err) }
        assertEquals("{}", File(pluginDir, "config/$stem/credentials.json").readText())
        assertNotEquals(Vektor.EXIT_OK, vektor("package config $jar --file credentials.json --from none.json").code)
        assertNotEquals(Vektor.EXIT_OK, vektor("package config no-such-$stem").code)
    }
}
