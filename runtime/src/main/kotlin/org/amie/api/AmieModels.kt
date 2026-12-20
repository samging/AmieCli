package org.amie.api

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import org.example.project.amp.AmpFolder
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.envBuilder.DEFAULT_ENV
import org.example.project.components.terminal.window.controller.envBuilder.ScriptEnvironments
import org.example.project.components.terminal.window.controller.huggingFace.HfImports
import org.example.project.components.terminal.window.controller.script.SandboxLogger
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import java.io.File

/**
 * amie from Java, or any JVM language, without a script: the models of an AMP folder opened as a script's initMod and
 * initModOptim open them (checked on their first open, refused while they fail), and a Hub repo imported into it. A
 * model is an [InteractionModel], AutoCloseable: `predict(text)`, `scores(text)`, `run(text)`, `run(feeds)`, `inputs`.
 *
 * ```java
 * import org.amie.api.AmieModels;
 * import org.example.project.components.terminal.integrations.amiePilot.InteractionModel;
 *
 * AmieModels.useAmp(new File("/path/to/AMP"));      // optional, before anything else: the app's AMP folder otherwise
 * String name = AmieModels.importFromHub("Xenova/distilbert-base-uncased-finetuned-sst-2-english", "sst2");
 * try (InteractionModel m = AmieModels.open(name)) {
 *     System.out.println(m.predict("I love it"));   // POSITIVE
 * }
 * ```
 */
object AmieModels {
    @Volatile private var settled: File? = null

    private val script: ScriptLogger by lazy {
        amp()
        SandboxLogger(ScriptEnvironments.open(DEFAULT_ENV), null, CoroutineScope(Dispatchers.IO))
    }

    /** Uses [folder] as the AMP folder. Only before the first [amp], [open], [openOptim] or [importFromHub]: one per process */
    @JvmStatic
    @Synchronized
    fun useAmp(folder: File) {
        settled?.let { check(it.absoluteFile == folder.absoluteFile) { "the AMP folder is already $it: useAmp goes before anything else" } }
        settled = AmpFolder.resolve(folder.path)
    }

    /** The AMP folder in use: the one [useAmp] gave, else AMIE_AMP_DIR, else the app's (as the amie interpreter's) */
    @JvmStatic
    @Synchronized
    fun amp(): File = settled ?: AmpFolder.resolve(null).also { settled = it }

    /** The model [name] names (in AMP/models, or an ONNX, .pt2 or .pte file by its path) as a script's initMod opens it */
    @JvmStatic
    fun open(name: String): InteractionModel = script.initMod(name)

    /** The model [name] names on ExecuTorch when it converts (kept converted), else on ONNX Runtime: a script's initModOptim */
    @JvmStatic
    fun openOptim(name: String): InteractionModel = script.initModOptim(name)

    /**
     * The Hugging Face [repo] (owner/name or its address) imported into AMP/models as [name] (blank: the repo's own),
     * its default files taken; nothing downloaded when it is there already. Answers the name to [open] it by
     */
    @JvmStatic
    fun importFromHub(repo: String, name: String): String {
        amp()
        return HfImports.ensure(repo, name)
    }
}
