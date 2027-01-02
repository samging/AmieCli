package org.example.project.components.terminal.window.controller.modelLoaders.bert

import kotlinx.coroutines.runBlocking
import org.example.project.FormerName
import org.example.project.components.terminal.window.controller.console.logInfo
import org.example.project.components.terminal.window.controller.huggingFace.HfException
import org.example.project.components.terminal.window.controller.huggingFace.HfFile
import org.example.project.components.terminal.window.controller.huggingFace.HfHub
import org.example.project.components.terminal.window.controller.huggingFace.HfModelAddress
import org.example.project.components.terminal.window.controller.huggingFace.HfRepo
import org.example.project.components.terminal.window.controller.util.bytes
import java.io.File
import java.nio.channels.FileChannel
import java.nio.file.StandardOpenOption

/**
 * The encoder every intent model is trained on, bge, which is too big to come with Vektor: the first model that needs it downloads it
 * from Hugging Face into the folder it is read from, `AMP/models/bert/bge`. Which files is written here, with their hashes, so
 * every machine trains on the same one. `VEKTOR_ENCODER_DOWNLOAD=no` downloads nothing.
 */
internal object EncoderDownload {
    const val REPO = "BAAI/bge-base-en-v1.5"
    const val COMMIT = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"

    val files = listOf(
        HfFile("onnx/model.onnx", 435811539, "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848"),
        HfFile("tokenizer.json", 711396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        HfFile("tokenizer_config.json", 366, "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3"),
        HfFile("special_tokens_map.json", 125, "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"),
        HfFile("config.json", 777, "bc00af31a4a31b74040d73370aa83b62da34c90b75eb77bfa7db039d90abd591"),
        HfFile("vocab.txt", 231508, "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
    )

    /** Downloads the encoder when the one of [path] is it and it isn't here; an exported bundle has its own, or none */
    fun ensure(path: String) {
        val folder = File(BundledModels.resolveEncoder(path))
        if (File(folder, MODEL).isFile || folder != File(BundledModels.encoder) || System.getProperty("vektor.models.dir") != null) return
        fetch(folder)
    }

    /** The files into [folder], once, whoever else on this machine wants them at the same moment; an IllegalStateException says why not */
    @Synchronized
    fun fetch(
        folder: File, hub: HfHub = HfHub(HfHub.client()), files: List<HfFile> = this.files,
        allowed: Boolean = FormerName.env("ENCODER_DOWNLOAD")?.lowercase() !in setOf("no", "false", "0"), say: (String) -> Unit = { logInfo(it, "encoder") },
    ) {
        if (File(folder, MODEL).isFile) return
        val byHand = "without a network, put ${files.joinToString { it.name }} of huggingface.co/$REPO into ${folder.path}, or name a folder that has them in ${BundledModels.ENCODER_NAME}/ with VEKTOR_MODELS_DIR"
        check(allowed) { "the encoder intent models are trained on isn't in ${folder.path}, and VEKTOR_ENCODER_DOWNLOAD says not to download it; $byHand" }
        val parent = folder.absoluteFile.parentFile
        check(parent.isDirectory || parent.mkdirs()) { "the encoder can't be downloaded: ${parent.path} can't be made" }
        // Another vektor downloading it is waited for, and has left it there then
        FileChannel.open(File(parent, ".${folder.name}.lock").toPath(), StandardOpenOption.CREATE, StandardOpenOption.WRITE).use { channel ->
            channel.lock().use {
                if (File(folder, MODEL).isFile) return
                say("the first intent model on this machine downloads its encoder, $REPO (${bytes(files.sumOf { it.size ?: 0 })}), into ${folder.path}")
                var quarter = 0
                try {
                    runBlocking {
                        hub.downloadFiles(HfRepo(REPO, COMMIT, files), files, folder, onProgress = { p ->
                            val now = (p.fraction * 4).toInt()
                            if (now in quarter + 1..3) { quarter = now; say("${now * 25}% of ${bytes(p.total)}") }
                        })
                    }
                } catch (e: HfException) {
                    throw IllegalStateException("the encoder intent models are trained on isn't here and can't be downloaded: ${e.message}. Run it again to go on, or, $byHand", e)
                }
                say("it is there, and stays for every intent model")
            }
        }
    }

    private const val MODEL = "model.onnx"
}
