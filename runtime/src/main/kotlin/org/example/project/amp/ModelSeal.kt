package org.example.project.amp

import org.example.project.util.treeFiles
import java.io.File
import java.nio.file.Files
import java.nio.file.attribute.PosixFilePermission

/**
 * Locks a model folder's files once they are in AMP: readable by the account the app runs as and writable by no one
 * (`r--------`), so nothing edits a model by accident and no other account reads it. The folders stay writable, so the
 * app can still remove or rename the model. This is tamper-evident, not tamper-proof: the owner of the files can chmod
 * them back, which is why the import also records each file's SHA-256 for a check later (`vektor hf verify`).
 */
object ModelSeal {
    private val readOnly = setOf(PosixFilePermission.OWNER_READ)

    /** Locks every file under [dir]; false where the file system has no POSIX permissions (Windows), which leaves them as they are */
    fun seal(dir: File): Boolean {
        if (!dir.isDirectory || "posix" !in dir.toPath().fileSystem.supportedFileAttributeViews()) return false
        dir.treeFiles().forEach { Files.setPosixFilePermissions(it.toPath(), readOnly) }
        return true
    }
}
