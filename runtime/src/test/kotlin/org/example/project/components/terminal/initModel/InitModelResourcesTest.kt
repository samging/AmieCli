package org.example.project.components.terminal.initModel

import vektor.floats
import vektor.tensorOf
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import org.example.project.components.terminal.initModel.ModelFixtures.IN
import org.example.project.components.terminal.initModel.ModelFixtures.MB
import org.example.project.components.terminal.initModel.ModelFixtures.TEXT
import org.example.project.components.terminal.window.controller.modelLoaders.bert.SharedEncoders
import ai.onnxruntime.OnnxTensor
import org.example.project.components.terminal.window.controller.modules.ModelPool
import org.example.project.components.terminal.window.controller.modules.OrtScopes
import org.example.project.components.terminal.window.controller.util.SystemStats
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * What initModel does to the process: it leaves the environment as it found it, gives back what it took when the model
 * closes (sessions, pool entries, threads, heap and native memory over many opens), and when resources run short
 * (memory, CPU, no GPU) it refuses or slows down with the reason rather than failing silently or leaving things open.
 */
class InitModelResourcesTest {
    private val vektor = ModelFixtures.script()

    @Test
    fun theEnvironmentIsLeftAsItWas() {
        ModelFixtures.importedFolder("res-env", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        // The first open loads ONNX Runtime and sets what it sets once; what follows must change nothing
        vektor.initModel("res-env").use { it.inference(TEXT) }
        val properties = System.getProperties().toMap()
        val before = ModelFixtures.held()
        repeat(5) { vektor.initModel("res-env").use { m -> m.inference(TEXT) } }
        val after = ModelFixtures.held()
        assertEquals(properties, System.getProperties().toMap(), "initModel changed system properties")
        assertEquals(before.ortSessions, after.ortSessions, "sessions left open")
        assertEquals(before.poolSessions, after.poolSessions, "pool entries left behind")
        // The shared ONNX Runtime environment is still there for the next model
        vektor.initModel("res-env").use { m -> assertEquals(ModelFixtures.OUT, m.inference(TEXT).size) }
    }

    @Test
    fun manyOpensLeakNothing() {
        ModelFixtures.importedFolder("res-leak", mapOf("model.onnx" to ModelFixtures.denseOnnx(inDim = 64, outDim = 16)))
        val text = (1..64).joinToString(" ") { "0.${it % 10}" }
        // Warm up: the first opens load libraries and fill caches once
        repeat(20) { vektor.initModel("res-leak").use { m -> m.inference(text) } }
        val before = ModelFixtures.held()
        repeat(200) { vektor.initModel("res-leak").use { m -> m.inference(text); m.run(FloatArray(64)) } }
        val after = ModelFixtures.held()
        assertEquals(before.ortSessions, after.ortSessions, "ONNX Runtime sessions leaked")
        assertEquals(before.poolSessions, after.poolSessions, "pool entries leaked")
        assertTrue(after.threads - before.threads <= 4, "threads grew from ${before.threads} to ${after.threads}")
        assertTrue(after.heapBytes - before.heapBytes < 32 * MB, "heap grew ${(after.heapBytes - before.heapBytes) / MB} MB over 200 opens")
        if (before.residentBytes > 0) assertTrue(after.residentBytes - before.residentBytes < 128 * MB,
            "native memory grew ${(after.residentBytes - before.residentBytes) / MB} MB over 200 opens")
    }

    @Test
    fun manyRunsOnOneSessionLeakNothing() {
        ModelFixtures.importedFolder("res-runs", mapOf("model.onnx" to ModelFixtures.denseOnnx(inDim = 64, outDim = 16)))
        vektor.initModel("res-runs").use { m ->
            repeat(200) { m.run(FloatArray(64)) }
            val before = ModelFixtures.held()
            repeat(5000) { m.run(FloatArray(64) { i -> i * 0.01f }) }
            val after = ModelFixtures.held()
            assertTrue(after.heapBytes - before.heapBytes < 32 * MB, "heap grew ${(after.heapBytes - before.heapBytes) / MB} MB over 5000 runs")
            if (before.residentBytes > 0) assertTrue(after.residentBytes - before.residentBytes < 64 * MB,
                "native memory grew ${(after.residentBytes - before.residentBytes) / MB} MB over 5000 runs: tensors are not closed")
        }
    }

    @Test
    fun runsWithoutAGpu() {
        // The build carries ONNX Runtime's CPU package: every model must run on the CPU alone
        assertTrue(OrtProvider.CPU in OrtEnvironment.getAvailableProviders())
        ModelFixtures.importedFolder("res-cpu-only", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("res-cpu-only").use { m -> assertEquals(ModelFixtures.OUT, m.inference(TEXT).size) }
    }

    @Test
    fun runsOnOneCpuThread() {
        val was = System.getProperty("vektor.ort.threads")
        System.setProperty("vektor.ort.threads", "1")
        try {
            ModelFixtures.importedFolder("res-one-thread", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
            vektor.initModel("res-one-thread").use { m -> assertEquals(ModelFixtures.OUT, m.inference(TEXT).size) }
        } finally {
            if (was == null) System.clearProperty("vektor.ort.threads") else System.setProperty("vektor.ort.threads", was)
        }
    }

    @Test
    fun manyThreadsOnOneModelGetTheSameAnswers() {
        ModelFixtures.importedFolder("res-contention", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("res-contention").use { m ->
            val input = FloatArray(IN) { it * 0.25f }
            val expected = m.run(input).values.single().floats()
            val pool = Executors.newFixedThreadPool(Runtime.getRuntime().availableProcessors() * 2)
            val results = (1..400).map { pool.submit<FloatArray> { m.run(input).values.single().floats() } }
            results.forEach { assertContentEquals(expected, it.get(30, TimeUnit.SECONDS)) }
            pool.shutdown()
            assertTrue(pool.awaitTermination(10, TimeUnit.SECONDS))
        }
    }

    @Test
    fun aTensorTooLargeForMemoryIsRefusedBeforeItIsMade() {
        ModelFixtures.importedFolder("res-huge", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        vektor.initModel("res-huge").use { m ->
            // A shape of 4 billion floats (16 GB) given 4 values: refused, never allocated
            assertFailsWith<Exception> { m.run(mapOf("input" to tensorOf(FloatArray(IN), 1_000_000_000L, IN.toLong()))) }
            assertEquals(ModelFixtures.OUT, m.inference(TEXT).size, "the model still answers")
        }
    }

    @Test
    fun aBrokenModelFileOpensNothing() {
        val whole = ModelFixtures.denseOnnx()
        ModelFixtures.importedFolder("res-broken", mapOf("model.onnx" to whole.copyOf(whole.size / 2)))
        val before = ModelFixtures.held()
        assertFailsWith<Exception> { vektor.initModel("res-broken") }
        val after = ModelFixtures.held()
        assertEquals(before.ortSessions, after.ortSessions)
        assertEquals(before.poolSessions, after.poolSessions)
    }

    @Test
    fun memoryPressureFreesTheIdleSessionsItMay() {
        ModelFixtures.importedFolder("res-pressure", mapOf("model.onnx" to ModelFixtures.denseOnnx()))
        val kept = OrtScopes.static("res-static") { vektor.initModel("res-pressure") }
        val pooled = OrtScopes.limited("res-limited", 3) { vektor.initModel("res-pressure") }
        try {
            assertTrue(OrtScopes.freeOldestIdle("test: memory is short"), "an idle session of a limited scope can go")
            assertNull(ModelPool.sessionOf(pooled), "the limited scope's idle session went")
            assertNotNull(ModelPool.sessionOf(kept), "a static scope's session is never freed for memory")
            assertEquals(ModelFixtures.OUT, kept.inference(TEXT).size)
        } finally {
            OrtScopes.free("res-static")
            OrtScopes.free("res-limited")
        }
    }

    @Test
    fun anEncoderThatWontLoadSaysHowMemoryStood() {
        val line = SharedEncoders.loadFailure("bge", 420 * MB, OutOfMemoryError("std::bad_alloc"), SystemStats.read())
        assertTrue(line.contains("bad_alloc"), line)
        assertTrue(line.contains("420"), line)
        assertTrue(line.contains("close sessions"), line)
    }
}
