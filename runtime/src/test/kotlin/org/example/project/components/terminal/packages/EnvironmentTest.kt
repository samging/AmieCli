package org.example.project.components.terminal.packages

import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.envBuilder.*
import org.example.project.getDirectory
import java.io.File
import java.util.jar.JarOutputStream
import java.util.zip.ZipEntry
import kotlin.test.*

/** The env of a script: what it declares, read before it runs, and which packages that makes. Every package is one written into the cache here, so nothing is downloaded */
class EnvironmentTest {
    private val stamp = System.nanoTime()
    private val group = "vektor.test$stamp"
    private val name = "env $stamp"
    private val cache = File(envRoot, "caches/modules-2/files-2.1/$group")
    private val said = java.util.Collections.synchronizedList(ArrayList<String>())

    @BeforeTest fun start() { headlessConsole = { said += it.message.orEmpty() } }
    @AfterTest fun stop() {
        headlessConsole = null
        cache.deleteRecursively()
        ScriptEnvironments.peek(name).dir.deleteRecursively()
        ScriptEnvironments.open(DEFAULT_ENV)
    }

    private fun kept(module: String, version: String, extension: String, text: String) =
        File(cache, "$module/$version/$module-$version.$extension").apply { parentFile.mkdirs(); writeText(text) }

    private fun pom(module: String, version: String, deps: String = "", more: String = "", packaging: String = "jar") {
        kept(module, version, "module.missing", "")
        if (packaging == "jar") jar(File(cache, "$module/$version/$module-$version.jar"))
        kept(module, version, "pom", "<project><groupId>$group</groupId><artifactId>$module</artifactId><version>$version</version><packaging>$packaging</packaging>$more<dependencies>$deps</dependencies></project>")
    }

    private fun jar(file: File) = file.apply { parentFile.mkdirs(); JarOutputStream(outputStream()).use { it.putNextEntry(ZipEntry("a.txt")); it.closeEntry() } }

    private fun dep(module: String, version: String?, more: String = "") =
        "<dependency><groupId>$group</groupId><artifactId>$module</artifactId>${version?.let { "<version>$it</version>" } ?: ""}$more</dependency>"

    private fun source(vararg imports: String) = ScriptEnvironments.open(name).also { it.source(EnvPlan(name, "local", imports.toList())) }
    private fun names(env: ScriptEnvironment) = env.packages.map { it.removePrefix("$group:") }

    @Test
    fun whatAScriptDeclares() {
        assertEquals(EnvPlan("prod", "ci", listOf("a:b:1", "x.jar")), EnvPlan.scan("vektor.import(SettingsEnv(\"prod\", \"ci\"))\nimport(\"a:b:1\"); vektor.implementation(\"x.jar\")\ndependency(\"a:b:1\")\nmy.import(\"c:d:1\")"))
        assertEquals(EnvPlan("e", "p", emptyList()), EnvPlan.scan("environment(SettingsEnv(activeProfile = \"p\", envName = \"e\"))"))
        assertEquals(EnvPlan(DEFAULT_ENV, DEFAULT_PROFILE, emptyList()), EnvPlan.scan("log(1)"))
        assertEquals("environment(SettingsEnv(\"new\", \"ci\"))\nlog(1)", EnvPlan.withEnv("environment(SettingsEnv(\"old\", \"ci\"))\nlog(1)", "new"))
        assertEquals("environment(SettingsEnv(\"new\"))\nlog(1)", EnvPlan.withEnv("vektor.import(SettingsEnv(\"old\"))\nlog(1)", "new"))
        assertEquals("// a script\n\nenvironment(SettingsEnv(\"new\"))\nlog(1)", EnvPlan.withEnv("// a script\n\nlog(1)", "new"))
        assertTrue(EnvPlan.namesEnv("environment(SettingsEnv(\"a\"))") && !EnvPlan.namesEnv("log(1)"))
        assertFailsWith<IllegalArgumentException> { Coordinate.parse("a:b") }
    }

    @Test
    fun versionsInTheirOrder() {
        val order = listOf("1.0-alpha1", "1.0-beta", "1.0-rc1", "1.0", "1.0.1", "1.2", "1.10", "2.0-SNAPSHOT", "2.0")
        for (i in order.indices) for (j in order.indices) assertEquals(i.compareTo(j), compareVersions(order[i], order[j]).coerceIn(-1, 1), "${order[i]} and ${order[j]}")
    }

    @Test
    fun theHighestVersionWinsAndExclusionsHold() {
        pom("low", "1.0"); pom("low", "2.0"); pom("left", "1.0", dep("low", "1.0") + dep("optional", "1.0", "<optional>true</optional>") + dep("test", "1.0", "<scope>test</scope>"))
        pom("right", "1.0", dep("low", "[2.0,3.0)") + dep("bad", "1.0", "<exclusions><exclusion><groupId>*</groupId><artifactId>worse</artifactId></exclusion></exclusions>"))
        pom("bad", "1.0", dep("worse", "1.0"))
        val env = source("$group:left:1.0", "$group:right:1.0")
        assertEquals(listOf("bad:1.0", "left:1.0", "low:2.0", "right:1.0"), names(env))
        assertEquals(4, env.jars().size)
        assertEquals(listOf("1.0" to "1.0", "1.0" to "1.0"), env.mavenPackages().map { it.declaredVersion to it.resolvedVersion })
        val parent = javaClass.classLoader
        val loader = env.classLoader(parent)
        assertNotSame(parent, loader); assertSame(loader, env.classLoader(parent))
        // Sourced again nothing is resolved, and one taken out takes along what only it needed
        source("$group:left:1.0")
        assertTrue(env.print().size == 4 && said.any { "sourced (4):" in it && "[env]" in it }, said.joinToString("\n"))
        assertTrue(env.remove("$group:right:1.0")); assertFalse(env.remove("$group:right:1.0"))
        assertEquals(listOf("left:1.0", "low:1.0"), names(env))
    }

    @Test
    fun aPomTakesFromItsParentAndABom() {
        pom("bom", "1.0", packaging = "pom", more = "<dependencyManagement><dependencies>${dep("managed", "3.0")}</dependencies></dependencyManagement>")
        pom("parent", "1.0", dep("inherited", "\${inherited.version}"), "<properties><inherited.version>4.0</inherited.version></properties>", "pom")
        pom("managed", "3.0"); pom("inherited", "4.0")
        kept("child", "1.0", "module.missing", ""); jar(File(cache, "child/1.0/child-1.0.jar"))
        kept("child", "1.0", "pom", "<project><parent><groupId>$group</groupId><artifactId>parent</artifactId><version>1.0</version></parent><artifactId>child</artifactId>" +
            "<dependencyManagement><dependencies>${dep("bom", "1.0", "<type>pom</type><scope>import</scope>")}</dependencies></dependencyManagement><dependencies>${dep("managed", null)}${dep("unknown", null)}</dependencies></project>")
        assertEquals(listOf("child:1.0", "inherited:4.0", "managed:3.0"), names(source("$group:child:1.0")))
        assertTrue(said.any { "unknown without a version, skipped" in it })
    }

    @Test
    fun gradlesOwnMetadataLeadsToTheJvmsVariant() {
        fun variant(platform: String, rest: String) = """{"name": "$platform", "attributes": {"org.gradle.usage": "java-runtime", "org.gradle.category": "library", "org.jetbrains.kotlin.platform.type": "$platform"}, $rest}"""
        kept("multi", "1.0", "module", """{"variants": [${variant("js", "\"files\": []")}, ${variant("jvm", """"available-at": {"group": "$group", "module": "multi-jvm", "version": "1.0"}""")}]}""")
        kept("multi-jvm", "1.0", "module", """{"variants": [${variant("jvm", """"files": [{"url": "multi-jvm-1.0.jar"}], "dependencies": [{"group": "$group", "module": "low", "version": {"requires": "1.0"}}, {"group": "org.jetbrains.kotlin", "module": "kotlin-stdlib", "version": {"requires": "2.0.0"}}]""")}]}""")
        jar(File(cache, "multi-jvm/1.0/multi-jvm-1.0.jar")); pom("low", "1.0")
        assertEquals(listOf("low:1.0", "multi-jvm:1.0", "multi:1.0"), names(source("$group:multi:1.0")).sorted())
    }

    @Test
    fun aLocalJarIsCopiedAndWhatIsntThereIsSaid() {
        val file = jar(File(getDirectory().toString(), "pluginDir/local-$stamp.jar"))
        kept("gone", "1.0", "module.missing", ""); kept("gone", "1.0", "pom.missing", "")
        try {
            val env = source(file.name, "none-$stamp.jar", "$group:gone:1.0", "nonsense")
            assertEquals(listOf("file:${file.name}"), env.packages)
            assertEquals(File(env.libsDir, file.name), env.localJar(file.name))
            for (part in listOf("jar none-$stamp.jar not found", "could not resolve $group:gone:1.0", "Expected group:module:version")) assertTrue(said.any { part in it }, part)
            assertTrue(isLocalJar("file:a.jar") && name.replace(' ', '_') in ScriptEnvironments.names())
            // The jar gone from pluginDir: the env still has its copy
            file.delete()
            assertEquals("env", env.copyLocalJar(file.name)!!.second)
            env.import(file.name)
            assertTrue(said.any { "already in environment" in it })
            assertNull(env.copyLocalJar("none-$stamp.jar"))
        } finally { file.delete() }
    }
}
