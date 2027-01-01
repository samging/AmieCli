package org.vektor.cli

import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread
import kotlin.test.*

class PrintedTest {
    @Test
    fun `a command keeps its output though one that began before it ends first`() {
        val before = System.out
        val began = CountDownLatch(1)
        val end = CountDownLatch(1)
        val server = thread { printed { began.countDown(); end.await(); 0 } }
        began.await()
        assertEquals("stopped", printed { end.countDown(); server.join(); print("stopped"); 0 }.out)
        assertSame(before, System.out)
    }
}
