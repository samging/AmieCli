package org.example.project.components.terminal.window.controller.modules

import org.example.project.components.terminal.conversion.NativeSessions
import org.example.project.components.terminal.window.controller.modelLoaders.bert.BertOnnxModel
import org.example.project.components.terminal.window.controller.modelLoaders.bert.SharedEncoders
import org.example.project.components.terminal.window.controller.modelLoaders.ManagedSession
import org.example.project.components.terminal.window.controller.modelLoaders.OrtSessions
import org.example.project.components.terminal.window.controller.modelLoaders.aoti.AotiVectorModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.DjlSessions
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.util.ModelMemory

/**
 * What each model loaded in this process uses, and what in the pool uses it. One row per thing in memory: an encoder is
 * one row however many models answer through it, so the rows can be added up.
 */
object ModelUsage {
    /** [runMillis] is null for a runtime whose runs aren't timed */
    data class Row(
        val key: String, val name: String, val kind: String, val took: ModelMemory.Took?,
        val runs: Int, val running: Int, val runMillis: Long?, val usedBy: List<String>,
    )

    /** Every model loaded now, the one that took most first. Cheap: nothing is loaded and no file is read */
    fun now(): List<Row> {
        val pooled = ModelPool.liveSessions
        val encoders = pooled.map { it.handle }.filterIsInstance<BertOnnxModel>()
        val ort = OrtSessions.all.map { s ->
            val encoder = encoders.firstOrNull { it.session === s }
            val (kind, users) = when {
                encoder != null -> "encoder" to encoderUsers(encoder)
                s.name.startsWith("module:") -> "model" to modelUsers(s.name.removePrefix("module:"))
                else -> "ONNX model" to ownerOf(ModelPool.sessionOfOrt(s))
            }
            row("ort:${s.id}", s.name.substringAfter(':'), kind, s, s.runs, s.running, s.runTimeMs, users)
        }
        val djl = DjlSessions.all.map { row("djl:${it.id}", it.name, it.engine, it, it.runs, it.running, it.runTimeMs, ownerOf(ModelPool.sessionOf(it))) }
        val native = NativeSessions.all.map { row("native:${it.id}", it.name, it.runtime, it, it.runs, it.running, it.runTimeMs, ownerOf(ModelPool.sessionOf(it))) }
        // These are listed nowhere but in the pool
        val aoti = pooled.mapNotNull { p -> (p.handle as? AotiVectorModel)?.let { row("aoti:${it.id}", it.name, "aoti", it, it.runs, it.running, null, ownerOf(p)) } }
        return (ort + djl + native + aoti).sortedByDescending { it.took?.bytes ?: 0 }
    }

    private fun row(key: String, name: String, kind: String, handle: Any, runs: Int, running: Int, millis: Long?, users: List<String>) =
        Row(key, name, kind, ModelMemory.of(handle), runs, running, millis, users)

    // The models the pool says need it; a listener or a build holds an encoder without being in the pool
    private fun encoderUsers(encoder: BertOnnxModel): List<String> {
        val models = ModelPool.dependentsOf(encoder)
        val others = (SharedEncoders.loadedOn(encoder.modelPath)?.holders ?: 0) - models.size
        return if (others > 0) models + "$others outside the pool" else models
    }

    // A head is its model's session's, and that of the groups over it
    private fun modelUsers(name: String): List<String> = ModelSessions.all.filter { it.name == name }
        .flatMap { listOf("model ${it.name} #${it.id}") + ownerOf(ModelPool.sessionOf(it)) + ModelPool.dependentsOf(it) }.distinct()

    private fun ownerOf(session: PooledSession?): List<String> = listOfNotNull(session?.owner?.ownerName)
}
