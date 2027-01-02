package org.example.project.components.terminal.initModel

import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.modelLoaders.bert.BundledModels
import org.example.project.components.terminal.window.controller.modelLoaders.bert.EncoderDownload
import org.example.project.components.terminal.window.controller.modelLoaders.bert.SharedEncoders
import org.junit.Assume.assumeTrue
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlin.concurrent.thread
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** The encoder's download, from a Hub of the test's own */
class EncoderDownloadTest {
    private val model = Random(1).nextBytes(300_000)
    private val tokenizer = "{}".toByteArray()
    private val hub = FakeHub().apply { repo(EncoderDownload.REPO, mapOf("onnx/model.onnx" to model, "tokenizer.json" to tokenizer)) }
    private val bert = Files.createTempDirectory("encoder").toFile()
    private val folder = File(bert, "bge")
    private val said = java.util.concurrent.CopyOnWriteArrayList<String>()

    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }
    private fun files(m: ByteArray = model) = listOf(HfFile("onnx/model.onnx", m.size.toLong(), sha(m)), HfFile("tokenizer.json", 2, sha(tokenizer)))
    private fun fetch(files: List<HfFile> = files(), base: String = hub.base, allowed: Boolean = true) =
        EncoderDownload.fetch(folder, HfHub(HfHub.client(), base), files, allowed) { said += it }

    @AfterTest fun clean() { hub.close(); bert.deleteRecursively() }

    @Test
    fun `it is downloaded once, its files beside each other`() {
        // Two at the same moment: the second finds what the first brought
        List(2) { thread { fetch() } }.forEach { it.join() }
        assertContentEquals(model, File(folder, "model.onnx").readBytes())
        assertContentEquals(tokenizer, File(folder, "tokenizer.json").readBytes())
        assertEquals(listOf("onnx/model.onnx", "tokenizer.json"), hub.downloaded.toList())
        assertTrue(EncoderDownload.REPO in said.first() && folder.path in said.first(), said.toString())
        assertEquals(listOf(".bge.lock", "bge"), bert.list()!!.sorted())
    }

    @Test
    fun `it goes on from where a download broke off`() {
        val incoming = File(bert, ".incoming-bge-${EncoderDownload.COMMIT.take(12)}").apply { mkdirs() }
        File(incoming, "model.onnx.part").writeBytes(model.copyOf(100_000))
        fetch()
        assertContentEquals(model, File(folder, "model.onnx").readBytes())
        assertFalse(incoming.exists())
    }

    @Test
    fun `other bytes than the ones written down are refused, and nothing takes their place`() {
        val other = files(Random(2).nextBytes(model.size))
        val e = assertFailsWith<IllegalStateException> { fetch(other) }
        assertTrue("can't be downloaded" in e.message!! && "VEKTOR_MODELS_DIR" in e.message!!, e.message)
        assertFalse(File(folder, "model.onnx").exists())
    }

    @Test
    fun `without a network, or when told not to, it says what to do`() {
        assertTrue("VEKTOR_MODELS_DIR" in assertFailsWith<IllegalStateException> { fetch(base = "http://127.0.0.1:1") }.message!!)
        assertTrue("VEKTOR_ENCODER_DOWNLOAD" in assertFailsWith<IllegalStateException> { fetch(allowed = false) }.message!!)
        assertEquals(emptyList(), hub.downloaded.toList())
    }

    @Test
    fun `a model that needs it asks for it`() {
        assumeTrue("the encoder is here", !File(BundledModels.encoder, "model.onnx").isFile)
        assertTrue("VEKTOR_ENCODER_DOWNLOAD" in assertFailsWith<IllegalStateException> { SharedEncoders.acquire(BundledModels.encoder) }.message!!)
    }
}
