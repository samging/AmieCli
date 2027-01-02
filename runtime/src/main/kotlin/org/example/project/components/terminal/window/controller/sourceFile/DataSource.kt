package org.example.project.components.terminal.window.controller.sourceFile

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.LabeledText
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.getDirectory
import java.io.File

/** Which column holds the text and which the label, inferred from the header names and the values */
data class DataStructure(val textColumn: String, val labelColumn: String)

/**
 * A labeled data file: val train = readFile(File("train.csv")); relate(train, File("test.csv")).
 * The related test file is what modelBuilder validates on instead of splitting the training data.
 * Relations are kept in AMP/relations.json, so reading train.csv again brings its test file back.
 */
class DataSource internal constructor(
    val file: File,
    val headers: List<String>,
    val rows: List<List<String>>,
    val structure: DataStructure,
) {
    var related: DataSource? = null
        private set

    val name: String get() = file.name
    val labels: List<String> get() = samples().map { it.label }.distinct().sorted()

    fun samples(): List<LabeledText> {
        val text = headers.indexOf(structure.textColumn)
        val label = headers.indexOf(structure.labelColumn)
        return rows.mapNotNull { row ->
            val t = row.getOrNull(text)?.trim().orEmpty()
            val l = row.getOrNull(label)?.trim().orEmpty()
            if (t.isEmpty() || l.isEmpty()) null else LabeledText(t, l)
        }
    }

    /** Relates a test file read with this source's structure; it validates the model trained on this one */
    fun relate(test: File): DataSource {
        val testSource = read(test.path, structure) ?: return this
        related = testSource
        saveRelation(file, testSource.file)
        val unseen = testSource.labels - labels.toSet()
        if (unseen.isNotEmpty()) logInternal("relate: ${testSource.name} has labels $unseen that ${name} doesn't train on", LogLevel.ERROR)
        val untested = labels - testSource.labels.toSet()
        if (untested.isNotEmpty()) logInternal("relate: ${testSource.name} has no rows for $untested, their recall can't be measured")
        logInternal("relate: $name -> ${testSource.name} (${testSource.rows.size} rows)")
        return this
    }

    /**
     * The file as pandas' `df.info()` lays a DataFrame out: the entries, each column with its non-null count and dtype
     * (int64, float64, bool or object, read off its values) and the role Vektor gave it, the dtypes, the size, and the
     * labels with their rows. What `log(readFile(File("x.csv")))` prints
     */
    fun info(): String {
        val textAt = headers.indexOf(structure.textColumn)
        val labelAt = headers.indexOf(structure.labelColumn)
        val dtypes = headers.indices.map { i -> dtype(rows.mapNotNull { it.getOrNull(i)?.trim()?.takeIf(String::isNotEmpty) }) }
        val table = listOf(listOf(" #", "Column", "Non-Null Count", "Dtype", "Role"), listOf("---", "------", "--------------", "-----", "----")) +
            headers.mapIndexed { i, h ->
                val filled = rows.count { it.getOrNull(i)?.isNotBlank() == true }
                listOf(" $i", h, "$filled non-null", dtypes[i], when (i) { textAt -> "text"; labelAt -> "label"; else -> "" })
            }
        val widths = table[0].indices.map { c -> table.maxOf { it[c].length } }
        val counts = samples().groupingBy { it.label }.eachCount().entries.sortedByDescending { it.value }
        return buildList {
            add("<class 'DataSource'> $name")
            add("RangeIndex: ${rows.size} entries" + if (rows.isEmpty()) "" else ", 0 to ${rows.size - 1}")
            add("Data columns (total ${headers.size} columns):")
            table.forEach { r -> add(r.mapIndexed { c, v -> v.padEnd(widths[c]) }.joinToString("  ").trimEnd()) }
            add("dtypes: " + dtypes.groupingBy { it }.eachCount().entries.sortedBy { it.key }.joinToString(", ") { "${it.key}(${it.value})" })
            add("file size: ${size(file.length())}")
            add("labels (${counts.size}): " + counts.joinToString(", ") { "${it.key} ${it.value}" })
            related?.let { add("test file: ${it.name} (${it.rows.size} entries)") }
        }.joinToString("\n")
    }

    private fun dtype(values: List<String>): String = when {
        values.isEmpty() -> "object"
        values.all { it.toLongOrNull() != null } -> "int64"
        values.all { it.toDoubleOrNull() != null } -> "float64"
        values.all { it.equals("true", true) || it.equals("false", true) } -> "bool"
        else -> "object"
    }

    private fun size(bytes: Long): String = when {
        bytes < 1024 -> "$bytes bytes"
        bytes < 1024 * 1024 -> "%.1f KB".format(bytes / 1024.0)
        else -> "%.1f MB".format(bytes / (1024.0 * 1024))
    }

    override fun toString() = "$name [text=${structure.textColumn}, label=${structure.labelColumn}, ${rows.size} rows${related?.let { ", test=${it.name}" } ?: ""}]"

    companion object {
        /** Reads a CSV with a header row; the structure is inferred unless given (a related test file reuses its train's) */
        fun read(path: String, structure: DataStructure? = null): DataSource? {
            val file = locate(path) ?: run {
                logInternal(notFound(path), LogLevel.ERROR)
                return null
            }
            if (file.extension.lowercase() != "csv") {
                logInternal("readFile: unsupported type .${file.extension}", LogLevel.ERROR)
                return null
            }
            val lines = unwrapQuotedLines(parseCsv(file.readText()).filter { row -> row.any { it.isNotBlank() } })
            if (lines.size < 2) {
                logInternal("readFile: ${file.name} needs a header and at least one row", LogLevel.ERROR)
                return null
            }
            val headers = lines[0].map { it.trim() }
            val rows = lines.drop(1)
            val chosen = structure?.takeIf { it.textColumn in headers && it.labelColumn in headers }
                ?: inferStructure(headers, rows) ?: run {
                    logInternal("readFile: couldn't find a text and a label column in ${file.name} $headers", LogLevel.ERROR)
                    return null
                }
            if (structure != null && chosen != structure) logInternal("readFile: ${file.name} doesn't have columns $structure, inferred $chosen")
            val source = DataSource(file, headers, rows, chosen)
            logInternal("readFile: $source")

            // Bring back the test file this one was related to earlier
            if (structure == null) loadRelations()[file.canonicalPath]?.let { test ->
                if (File(test).isFile) source.relate(File(test))
            }
            return source
        }

        /**
         * The rows of the csv [file] as [read] takes them, its columns inferred, without a line in the log or its test
         * file brought back; null when it can't be read. For a model's data read again, such as by LeakageCheck
         */
        fun quietSamples(file: File): List<LabeledText>? = runCatching {
            if (file.extension.lowercase() != "csv") return null
            val lines = parseCsv(file.readText()).filter { row -> row.any { it.isNotBlank() } }
            if (lines.size < 2) return null
            val headers = lines[0].map { it.trim() }
            val rows = lines.drop(1)
            DataSource(file, headers, rows, inferStructure(headers, rows) ?: return null).samples()
        }.getOrNull()

        /**
         * Says where [path] was looked for and, when AMP holds csv files, the ones whose names come closest: a data file
         * is found as given (from the folder Vektor was started in), in AMP/, in AMP/pluginDir/ or in AMP/datasets/
         */
        internal fun notFound(path: String): String {
            val amp = File(getDirectory().toString())
            val where = if (File(path).isAbsolute) path else "${File(path).absoluteFile.parentFile.path}, ${amp.path}, ${File(amp, "pluginDir").path} or ${File(amp, Datasets.FOLDER).path}"
            val stem = File(path).nameWithoutExtension.lowercase()
            val csvs = (amp.listFiles().orEmpty().toList() + File(amp, "pluginDir").listFiles().orEmpty() + File(amp, Datasets.FOLDER).listFiles().orEmpty())
                .filter { it.isFile && it.extension.equals("csv", ignoreCase = true) }.map { it.name }.distinct().sorted()
            val close = csvs.filter { n -> val s = n.substringBeforeLast('.').lowercase(); stem.isNotEmpty() && (stem in s || s in stem) }
            val shown = close.ifEmpty { csvs }.take(6)
            return "readFile: $path not found in $where" + if (shown.isEmpty()) "" else
                "; AMP has ${shown.joinToString(", ")}" + (if (close.isEmpty() && csvs.size > shown.size) " and ${csvs.size - shown.size} more" else "")
        }

        /** The file a data path names: as given, in AMP/, in AMP/pluginDir/ or in AMP/datasets/ */
        fun locate(path: String): File? {
            val given = File(path)
            val amp = File(getDirectory().toString())
            return (if (given.isAbsolute) listOf(given) else listOf(given, File(amp, path), File(amp, "pluginDir/$path"), File(amp, "${Datasets.FOLDER}/$path")))
                .firstOrNull { it.isFile }
        }

        /** Whether the file lives under AMP/, where a model's data is looked for by its name later on */
        fun inAmp(file: File): Boolean = file.canonicalPath.startsWith(File(getDirectory().toString()).canonicalPath + File.separator)

        /**
         * The file as AMP/<name>: a csv picked from anywhere else on the machine is copied in (a newer copy replaces
         * the one there), so the model that trains or validates on it finds it again by its name. A file already
         * under AMP/ is returned as it is. Throws when the file is gone (deleted or moved since the page listed it), so
         * the page says that rather than that it has no columns to train on.
         */
        fun importIntoAmp(file: File): File {
            require(file.isFile) { "${file.name} is not there any more; it was moved or deleted" }
            if (inAmp(file)) return file
            val amp = File(getDirectory().toString()).apply { mkdirs() }
            val target = File(amp, file.name)
            if (!target.isFile || target.lastModified() < file.lastModified() || target.length() != file.length()) {
                file.copyTo(target, overwrite = true)
                logInternal("data: ${file.name} copied into AMP/ from ${file.parent}")
            }
            return target
        }
    }
}

private const val NOT_READ = "No data: the file wasn't read (the line above says why)"

/**
 * The file as pandas' df.info() lays it out, with no !! needed: `readFile(File("x.csv")).info()`. A file that wasn't read (not
 * found, no text or label column) says so instead. Every script imports it
 */
fun DataSource?.info(): String = this?.info() ?: NOT_READ

private val labelHints = listOf("label", "labels", "class", "intent", "target", "category", "tag", "y")
private val textHints = listOf("text", "sentence", "utterance", "content", "message", "input", "query", "x")

/**
 * The label is a hinted column, else the one with the fewest distinct values (at least 2, repeated across rows);
 * the text is a hinted column, else the remaining column with the longest values.
 */
fun inferStructure(headers: List<String>, rows: List<List<String>>): DataStructure? {
    if (headers.size < 2) return null
    fun values(i: Int) = rows.mapNotNull { it.getOrNull(i)?.trim()?.takeIf(String::isNotEmpty) }
    val stats = headers.indices.associateWith { i ->
        val v = values(i)
        Triple(v.toSet().size, if (v.isEmpty()) 0.0 else v.sumOf { it.length }.toDouble() / v.size, v.size)
    }
    fun hinted(hints: List<String>, exclude: Int?) =
        hints.firstNotNullOfOrNull { h -> headers.indices.firstOrNull { it != exclude && headers[it].lowercase() == h } }

    val label = hinted(labelHints, null)
        ?: stats.filter { (_, s) -> s.first >= 2 && s.first <= maxOf(2, s.third / 2) }.minByOrNull { (_, s) -> s.first }?.key
        ?: return null
    val text = hinted(textHints, label)
        ?: stats.filter { it.key != label }.maxByOrNull { (_, s) -> s.second }?.key
        ?: return null
    return DataStructure(headers[text], headers[label])
}

/**
 * A file whose every line is quoted whole, as some spreadsheet exports write it ("text,label" then "the floor is
 * dirty,clean"), reads as one column; each line is read again as the row it holds. A real one-column file is kept.
 */
internal fun unwrapQuotedLines(rows: List<List<String>>): List<List<String>> {
    if (rows.isEmpty() || rows.any { it.size != 1 } || !rows[0][0].contains(',')) return rows
    val unwrapped = rows.map { parseCsv(it[0]).firstOrNull().orEmpty() }
    return if (unwrapped.all { it.size == unwrapped[0].size }) unwrapped else rows
}

// RFC 4180: quoted fields may hold commas, quotes ("") and newlines. The byte order mark Excel begins a "CSV UTF-8" file
// with is no part of the first column's name
fun parseCsv(content: String): List<List<String>> {
    val rows = mutableListOf<List<String>>()
    var row = mutableListOf<String>()
    val field = StringBuilder()
    var quoted = false
    var i = if (content.startsWith('\uFEFF')) 1 else 0
    while (i < content.length) {
        val c = content[i]
        when {
            quoted && c == '"' && content.getOrNull(i + 1) == '"' -> { field.append('"'); i++ }
            c == '"' -> quoted = !quoted
            !quoted && c == ',' -> { row += field.toString(); field.clear() }
            !quoted && (c == '\n' || c == '\r') -> {
                if (c == '\r' && content.getOrNull(i + 1) == '\n') i++
                row += field.toString(); field.clear()
                rows += row; row = mutableListOf()
            }
            else -> field.append(c)
        }
        i++
    }
    if (field.isNotEmpty() || row.isNotEmpty()) { row += field.toString(); rows += row }
    return rows
}

private val relationsJson = Json { prettyPrint = true }
private val relationsFile: File get() = File(getDirectory().toString(), "relations.json")

private fun loadRelations(): Map<String, String> =
    runCatching { relationsJson.decodeFromString<Map<String, String>>(relationsFile.readText()) }.getOrElse { emptyMap() }

private fun saveRelation(train: File, test: File) {
    val relations = loadRelations() + (train.canonicalPath to test.canonicalPath)
    relationsFile.parentFile.mkdirs()
    relationsFile.writeText(relationsJson.encodeToString(relations))
}
