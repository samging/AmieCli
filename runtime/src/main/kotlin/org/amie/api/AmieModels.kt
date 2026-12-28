package org.amie.api

import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.script.ScriptLogger
import java.io.File
import java.util.function.Consumer

/** [VInterp] by the name it had before, for the programs that were written with it: each call is that one's */
@Deprecated("AmieModels is called VInterp now", ReplaceWith("VInterp", "org.amie.api.VInterp"))
object AmieModels {
    @JvmStatic fun useAmp(folder: File) = VInterp.useAmp(folder)
    @JvmStatic fun amp(): File = VInterp.amp()
    @JvmStatic fun home(): File? = VInterp.home()
    @JvmStatic fun open(name: String): InteractionModel = VInterp.open(name)
    @JvmStatic fun openOptim(name: String): InteractionModel = VInterp.openOptim(name)
    @JvmStatic fun importFromHub(repo: String, name: String): String = VInterp.importFromHub(repo, name)
    @JvmStatic fun script(): ScriptLogger = VInterp.script()
    @JvmStatic @Throws(Exception::class) fun <T> run(name: String, block: AmieBlock<T>): T = VInterp.run(name, block)
    @JvmStatic @Throws(Exception::class) fun <T> run(name: String, env: String, block: AmieBlock<T>): T = VInterp.run(name, env, block)
    @JvmSynthetic @JvmName("runBlock") fun <T> run(name: String, block: ScriptLogger.() -> T): T = VInterp.run(name, block)
    @JvmSynthetic @JvmName("runBlockIn") fun <T> run(name: String, env: String, block: ScriptLogger.() -> T): T = VInterp.run(name, env, block)
    @JvmStatic fun onLog(lines: Consumer<String>?) = VInterp.onLog(lines)
    @JvmStatic fun sessions(): List<String> = VInterp.sessions()
    @JvmStatic fun terminate(what: String): Int = VInterp.terminate(what)
}
