package org.example.project.robustness

import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.envBuilder.envRoot
import org.example.project.components.terminal.window.controller.pluginEngine.JarInspector
import org.example.project.components.terminal.window.controller.script.ScriptEngineCache
import org.example.project.components.terminal.window.controller.script.ScriptRunner
import org.example.project.getDirectory
import java.io.File
import java.lang.ref.WeakReference
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** What is done over and over gives back what it took: the heap after many runs is the heap after a few */
class LeakTest {
    private val stamp = System.nanoTime()
    private val name = "leak_$stamp"
    private val jars = ArrayList<File>()

    @AfterTest fun clean() {
        jars.forEach { it.delete() }
        File(envRoot, name).deleteRecursively()
    }

    private fun heap(): Long {
        repeat(4) { System.gc(); Thread.sleep(40) }
        return Runtime.getRuntime().let { it.totalMemory() - it.freeMemory() }
    }

    private fun gone(what: WeakReference<*>): Boolean = (1..40).any { System.gc(); Thread.sleep(25); what.get() == null }

    private fun jar(at: Int) = File(getDirectory().toString(), "pluginDir/leak-$stamp-$at.jar").apply {
        parentFile.mkdirs()
        JarOutputStream(outputStream()).use { it.putNextEntry(ZipEntry("a$at.txt")); it.closeEntry() }
        jars += this
    }

    @Test
    fun manyRunsOfAScriptHoldNoMoreThanAFew() {
        fun run(times: Int) = repeat(times) { assertNull(ScriptRunner.run("val x$it = $it\nlog(x$it)")) }
        run(3)
        val before = heap()
        run(12)
        val grew = (heap() - before) / MB
        println("leak: 12 runs hold $grew MB")
        assertTrue(grew < 12, "12 runs hold $grew MB more than 3 did: the compiler of each is kept")
    }

    @Test
    fun theEngineOfAnEnvThatChangedIsLetGo() {
        val env = ScriptEnvironments.peek(name)
        val parent = ScriptEngineCache.classLoader
        fun engineOf(at: Int): WeakReference<ClassLoader> {
            env.source(EnvPlan(name, "local", listOf(jar(at).name)))
            return WeakReference(env.classLoader(parent)).also { assertNotNull(ScriptEngineCache.engineFor(it.get()!!)) }
        }
        val first = engineOf(1)
        val second = engineOf(2)
        assertTrue(gone(first), "the class loader of the jars before is still held")
        assertNotNull(second.get(), "the one in use stays")
    }

    @Test
    fun aJarThatIsGoneIsForgotten() {
        val file = jar(3)
        val read = WeakReference(assertNotNull(JarInspector.inspect(file)))
        file.delete()
        assertNull(JarInspector.inspect(file))
        assertTrue(gone(read), "what was read of a deleted jar is still held")
    }

    private companion object { const val MB = 1L shl 20 }
}
