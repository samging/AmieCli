package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import kotlin.test.*

/** Models asked together: the groups of an env, and the swarm over one */
class GroupsTest {
    private val names = listOf("one", "two").map { "grp-$it-${System.nanoTime()}" }
    private val group = "group ${System.nanoTime()}"
    private val opener = ModelSessions.opener

    @BeforeTest fun start() { names.forEach { buildTopics(it) }; ModelSessions.opener = ::HeadModel }

    @AfterTest fun stop() {
        ModelSessions.closeAll(); ModelSessions.opener = opener
        listOf(DEFAULT, "prod").forEach { ModelGroups.delete(group, it) }
        names.forEach(::deleteModule)
        ModelGroups.dirOf("prod").deleteRecursively()
    }

    @Test
    fun aGroupIsKeptPerEnv() {
        ModelGroups.create(group, names.take(1), DEFAULT)
        ModelGroups.create(group, names.drop(1), "prod")
        ModelGroups.add(group, names[1], DEFAULT)
        assertEquals(names, ModelGroups.find(group)!!.models)
        assertEquals(names.drop(1), ModelGroups.find(group, "prod")!!.models)
        assertEquals(listOf(group, "$group (prod)"), ModelGroups.ofModel(names[1]))
        assertTrue(ModelGroups.setIcon(group, "chat", "prod") && ModelGroups.find(group, "prod")!!.icon == "chat")
        assertTrue(ModelGroups.remove(group, names[0], DEFAULT))
        assertFalse(ModelGroups.remove("no such", names[0], DEFAULT) || ModelGroups.setIcon("no such", null) || ModelGroups.delete("no such"))
        assertTrue(ModelGroups.print().any { it.startsWith("$group (env prod)") })
        assertFailsWith<IllegalArgumentException> { ModelGroups.create("a/b", names) }
        assertTrue("no-such-model" in assertFailsWith<IllegalArgumentException> { ModelGroups.create(group, listOf("no-such-model")) }.message!!)
    }

    @Test
    fun aGroupsFileWrittenByHandLosesNothing() {
        val file = java.io.File(ModelGroups.dirOf("prod"), "groups.json").apply { parentFile.mkdirs() }
        fun entry(name: String, vararg models: String) = """{"name":"$name","models":[${models.joinToString { "\"$it\"" }}]}"""
        fun held() = ModelGroups.of("prod").associate { it.name to it.models }
        // A name twice is one group with the models of both, after a change too
        file.writeText("""{"groups":[${entry("home", "a", "b")},${entry("home", "b", "c")},${entry("work", "a")}]}""")
        assertEquals(mapOf("home" to listOf("a", "b", "c"), "work" to listOf("a")), held())
        assertTrue(ModelGroups.setIcon("home", "chat", "prod"))
        assertEquals(mapOf("home" to listOf("a", "b", "c"), "work" to listOf("a")), held())
        // One that can't be read whole gives what it can, and nothing is written over it
        for ((text, read) in listOf(
            """{"groups":[${entry("home", "a")},{"models":["b"]},${entry("work", "c")}]}""" to setOf("home", "work"),
            """{"groups":[${entry("home", "a")},${entry("work", "c")},]}""" to emptySet(),
            """{"home":{"models":["a"]}}""" to emptySet(),
        )) {
            file.writeText(text)
            assertEquals(read, held().keys)
            assertTrue("left as it is" in assertFailsWith<IllegalStateException> { ModelGroups.create(group, names, "prod") }.message!!)
            assertEquals(text, file.readText())
        }
        // A model goes though a group that names it can't be changed
        file.writeText("""{"groups":[${entry("home", names[0])},{"models":[]}]}""")
        assertTrue(deleteModule(names[0]))
        buildTopics(names[0])
        file.delete()
        assertEquals(names, ModelGroups.create(group, names, "prod").models)
        assertEquals(listOf("groups.json"), file.parentFile.list()!!.toList())
    }

    @Test
    fun aSwarmMergesAndVotes() {
        ModelGroups.create(group, names)
        val swarm = ModelGroups.open(group)
        assertSame(swarm, ModelGroups.open(group))
        assertEquals("weather", swarm.vote("cold rain"))
        assertEquals(names.associateWith { "lights" }, swarm.each("a lamp"))
        assertEquals(3, swarm.inference("a lamp").size)
        assertEquals("lights", swarm.combined("a lamp").vote)
        assertEquals(names.toSet(), swarm.ask("a lamp").keys)
        assertEquals(5, swarm.runs)
        assertTrue(swarm.keepTexts && "classify" in swarm.abilities && "fineTune" !in swarm.abilities)
        assertTrue(ModelGroups.print().any { "open as swarm" in it })
        // A model closed under it: the next open makes a whole swarm again
        swarm.models.first().close()
        val again = ModelGroups.open(group)
        assertNotSame(swarm, again)
        assertTrue(swarm.closed && again.models.none { it.closed })
        assertTrue(ModelGroups.closeSwarm(again.id))
        assertEquals(emptyList(), ModelSessions.all.filter { it.name in names })
        assertFailsWith<IllegalStateException> { again.vote("x") }
        assertFalse(ModelGroups.closeSwarm(again.id))
    }

    @Test
    fun oneModelFailingLeavesTheOthersAnswers() {
        ModelGroups.create(group, names)
        ModelSessions.opener = { if (it == names[0]) error("broken head") else HeadModel(it) }
        assertEquals(names.drop(1), ModelGroups.open(group).names)
        ModelGroups.closeAll()
        ModelSessions.opener = { error("broken") }
        assertFailsWith<IllegalStateException> { ModelGroups.open(group) }
        assertTrue("makes one" in assertFailsWith<IllegalArgumentException> { ModelGroups.open("no such group") }.message!!)
    }

    private companion object { const val DEFAULT = "default" }
}
