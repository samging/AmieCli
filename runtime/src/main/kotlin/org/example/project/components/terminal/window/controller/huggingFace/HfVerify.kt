package org.example.project.components.terminal.window.controller.huggingFace

import java.io.File
import java.security.MessageDigest

/** What a file's bytes hash to: the two ids the Hub lists a file by, its SHA-256 (an LFS file's) and its git blob id (every file's) */
data class HfDigest(val sha256: String, val gitOid: String, val size: Long)

/**
 * Checks files against what the Hub says they are, as `hf cache verify` does: an LFS file (the weights) by the SHA-256
 * of its `lfs.oid`, any other by its git blob id (SHA-1 of `blob <size>\0` and the bytes). A file the Hub listed with
 * no hash is checked by its size alone. After an import, [verify] checks a model folder against its `source.json`.
 */
object HfVerify {
    private const val BUFFER = 1 shl 20

    /**
     * Both ids of [file] in one read. [check] is called between chunks and may throw to stop (a cancelled download), so
     * a model of gigabytes doesn't hold up a cancel
     */
    fun digest(file: File, check: () -> Unit = {}): HfDigest {
        val size = file.length()
        val sha256 = MessageDigest.getInstance("SHA-256")
        val git = MessageDigest.getInstance("SHA-1").apply { update("blob $size\u0000".toByteArray(Charsets.US_ASCII)) }
        file.inputStream().use { input ->
            val buffer = ByteArray(BUFFER)
            while (true) {
                check()
                val n = input.read(buffer)
                if (n < 0) break
                sha256.update(buffer, 0, n)
                git.update(buffer, 0, n)
            }
        }
        return HfDigest(hex(sha256.digest()), hex(git.digest()), size)
    }

    /** Why [digest] is not the file the Hub lists as [expected]; null when it is */
    fun mismatch(expected: HfFile, digest: HfDigest): String? = when {
        expected.size != null && expected.size != digest.size -> "its size is ${digest.size} bytes, the Hub lists ${expected.size}"
        expected.sha256 != null && !expected.sha256.equals(digest.sha256, ignoreCase = true) -> "its SHA-256 is ${digest.sha256.take(12)}…, the Hub lists ${expected.sha256.take(12)}…"
        expected.sha256 == null && expected.oid != null && !expected.oid.equals(digest.gitOid, ignoreCase = true) -> "its git id is ${digest.gitOid.take(12)}…, the Hub lists ${expected.oid.take(12)}…"
        else -> null
    }

    /**
     * Every file [source] lists checked in [dir]: gone, resized or changed since the import, one line each; empty when
     * the folder is as it came. A file listed without a SHA-256 (an import from before they were kept) is checked by size
     */
    fun verify(dir: File, source: ImportedSource, check: () -> Unit = {}): List<String> = source.files.mapNotNull { f ->
        val file = File(dir, f.path)
        when {
            !file.isFile -> "${f.path} is missing"
            file.length() != f.size -> "${f.path} is ${file.length()} bytes, ${f.size} were imported"
            f.sha256 != null && !digest(file, check).sha256.equals(f.sha256, ignoreCase = true) -> "${f.path} has changed since the import: its SHA-256 is not the one recorded"
            else -> null
        }
    }

    private fun hex(bytes: ByteArray): String = bytes.joinToString("") { "%02x".format(it) }
}
