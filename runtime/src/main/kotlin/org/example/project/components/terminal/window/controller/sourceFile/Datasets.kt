package org.example.project.components.terminal.window.controller.sourceFile

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.pluginEngine.GitHubJars
import org.example.project.getDirectory
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * The labeled texts people share in [REPO], a folder `data/<name>` each: train.csv, a test.csv when it has one, and dataset.json. A
 * set is kept as `AMP/datasets/<name>.csv`, `<name>-test.csv` and `<name>.json`, by names of its own, since a model notes the name of
 * the file it was trained on. All of it is from one commit, which `<name>.json` says.
 */
object Datasets {
    const val REPO = "samging/VektorData"
    const val FOLDER = "datasets"

    private val plain = Regex("[a-z0-9]+(-[a-z0-9]+)*")
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = true }

    /** dataset.json, as the repository's check wants it, and the [commit] it is from */
    @Serializable
    private data class Card(
        val description: String = "", val models: List<String> = emptyList(), val languages: List<String> = emptyList(),
        val license: String = "", val author: String = "", val source: String? = null, val commit: String = "",
    )

    @Serializable
    private data class Item(val name: String, val type: String = "")

    private fun folder() = File(getDirectory().toString(), FOLDER)

    /** The set [name], downloaded when it isn't here or to [update] it, its test rows related to it */
    @Synchronized
    fun open(name: String, update: Boolean = false): DataSource {
        val wanted = name.trim()
        // A name is a folder there and a file here: nothing else goes into an address or a path
        require(plain.matches(wanted) && wanted.length <= 64) { "dataset(\"$wanted\"): a set's name is small letters, digits and dashes, such as \"house-commands\"; a file of yours is read with readFile(File(...))" }
        val train = File(folder(), "$wanted.csv")
        if (update || !train.isFile) download(wanted)
        val data = DataSource.read(train.path) ?: throw IllegalStateException("dataset(\"$wanted\"): ${train.path} can't be read; dataset(\"$wanted\", update = true) downloads it again")
        File(folder(), "$wanted-test.csv").takeIf { it.isFile }?.let(data::relate)
        return data
    }

    private fun download(name: String) {
        val commit = (ask("commits/HEAD", "application/vnd.github.sha") ?: throw IOException("dataset: github.com/$REPO has no commits")).decodeToString().trim()
        fun file(path: String) = ask("contents/$path?ref=$commit", "application/vnd.github.raw+json")
        val train = file("data/$name/train.csv") ?: throw IllegalArgumentException("dataset(\"$name\"): github.com/$REPO has no such set; it has ${names(commit)}")
        val test = file("data/$name/test.csv")
        val card = file("data/$name/dataset.json")?.let { runCatching { json.decodeFromString<Card>(it.decodeToString()) }.getOrNull() } ?: Card()
        folder().mkdirs()
        val testFile = File(folder(), "$name-test.csv")
        if (test == null) testFile.delete() else write(testFile, test)
        write(File(folder(), "$name.json"), json.encodeToString(Card.serializer(), card.copy(commit = commit)).toByteArray())
        // Last: where it is, the rest is
        write(File(folder(), "$name.csv"), train)
        logInternal("dataset: $name downloaded into AMP/$FOLDER from github.com/$REPO at ${commit.take(7)}" +
            listOfNotNull(card.description.ifBlank { null }, card.author.ifBlank { null }?.let { "by $it" }, card.license.ifBlank { null }?.let { "license $it" }).joinToString("; ").let { if (it.isEmpty()) "" else ": $it" })
    }

    private fun names(commit: String): String = ask("contents/data?ref=$commit", "application/vnd.github+json")
        ?.let { json.decodeFromString<List<Item>>(it.decodeToString()) }.orEmpty().filter { it.type == "dir" }.map { it.name }.sorted()
        .let { all -> if (all.isEmpty()) "none" else all.take(30).joinToString() + if (all.size > 30) " and ${all.size - 30} more" else "" }

    private fun ask(path: String, accept: String): ByteArray? = try {
        GitHubJars.get("${GitHubJars.api}/repos/$REPO/$path", accept)
    } catch (e: IOException) {
        throw IOException("dataset: github.com/$REPO can't be asked: ${e.message ?: e.javaClass.simpleName}", e)
    }

    private fun write(file: File, bytes: ByteArray) {
        val part = File.createTempFile(file.name, ".part", file.parentFile)
        try {
            part.writeBytes(bytes)
            Files.move(part.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING)
        } finally {
            part.delete()
        }
    }
}
