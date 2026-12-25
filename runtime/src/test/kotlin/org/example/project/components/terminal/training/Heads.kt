package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import java.io.File
import java.util.concurrent.atomic.AtomicInteger

/** A built model opened with [Topics] for its encoder: the head it has on disk when it is opened answers */
internal class HeadModel(name: String) : InteractionModel {
    private val manifest = readModule(name)!!.second
    private val net = OnnxHead.read(File(readModule(name)!!.first, manifest.model)).toDenseNet()
    @Volatile var closed = false
        private set
    init { opened.incrementAndGet() }

    override val abilities get() = setOf("run", "classify")
    override fun inference(text: String): List<String> {
        check(!closed) { "asked after its close" }
        val p = net.predictProbabilities(Topics.vector(text))
        return p.indices.sortedByDescending { p[it] }.map { "${manifest.labels[it]}:${p[it]}" }
    }
    override fun getStatus(): Any = "v${manifest.version}"
    override fun close() { closed = true }

    companion object { val opened = AtomicInteger() }
}

/** Builds [name] on [Topics]' rows with a small head, whatever was there under the name before */
internal fun buildTopics(name: String, options: BuildOptions = BuildOptions(candidates = listOf(Architecture(hidden = emptyList(), epochs = 60))), data: String? = null): File? {
    if (moduleExists(name)) deleteModule(name)
    LabelQueue.fileFor(name).delete()
    return buildClassifier(Topics.rows(), name, encoder = "topics", dataName = data, options = options, embedder = Topics)
}
