package org.vektor.cli

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class OnnxCommandTest {
    @Test
    fun `a map is pairs of output and input`() {
        assertEquals(listOf("a" to "b", "/c/d" to "e"), OnnxCommand.connections("a=b, /c/d=e"))
        assertEquals(emptyList(), OnnxCommand.connections(null))
        for (bad in listOf("a", "a=", "=b", "a=b=c", "a=b,c")) assertNull(OnnxCommand.connections(bad), bad)
    }

    @Test
    fun `what the command line can't mean is a usage error`() {
        val options = Options()
        for (args in listOf(listOf("merge", "a.onnx", "-o", "x.onnx"), listOf("merge", "a.onnx", "b.onnx"), listOf("view", "a.onnx", "--port", "x"), listOf("merge", "a", "b", "--paralel"))) {
            assertEquals(Vektor.EXIT_USAGE, OnnxCommand.run(args, options), args.toString())
        }
    }
}
