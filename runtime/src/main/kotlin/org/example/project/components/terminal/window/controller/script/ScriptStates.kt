package org.example.project.components.terminal.window.controller.script

import org.example.project.getDirectory
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * What saveState, loadState and listStates keep: one JSON text per name in `AMP/states/<name>.json`, on this machine
 * only. A name is [A-Za-z0-9._-]{1,64}, so it can never reach outside the folder. A save writes a temporary file and
 * moves it into place, so a state is never read half written.
 */
internal object ScriptStates {
    private val validName = Regex("[A-Za-z0-9._-]{1,64}")

    /** `AMP/states`, or [root] for a test */
    @Volatile internal var root: File? = null
    private val dir: File get() = root ?: File(getDirectory().toString(), "states")

    private fun fileOf(name: String): File {
        require(validName.matches(name) && name != "." && name != "..") { "a state name is 1 to 64 of A-Z a-z 0-9 . _ -, not '$name'" }
        return File(dir, "$name.json")
    }

    fun save(name: String, json: String) {
        val target = fileOf(name)
        dir.mkdirs()
        val temp = File(dir, ".$name.json.part").apply { writeText(json) }
        Files.move(temp.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }

    /** The JSON text saved under [name]; null when there is none */
    fun load(name: String): String? = fileOf(name).takeIf { it.isFile }?.readText()

    /** Every saved name, sorted */
    fun names(): List<String> =
        dir.listFiles { f -> f.isFile && f.name.endsWith(".json") && !f.name.startsWith(".") }.orEmpty().map { it.name.removeSuffix(".json") }.sorted()
}
