package org.example.project.util

import java.io.File
import java.io.IOException
import java.nio.file.FileVisitResult
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.SimpleFileVisitor
import java.nio.file.attribute.BasicFileAttributes

/*
 * Folders that may have symbolic links in them: a model's files are often links into a download cache, and a folder of AMP
 * can be a link to another disk. Kotlin's deleteRecursively and walkTopDown go through a link as through a folder: the one
 * deletes what it points at, the other goes round a loop of links. These two don't.
 */

/**
 * Deletes this file, or this folder with everything in it. A symbolic link goes as the link it is: what it points at is
 * never touched. What can't be deleted stays and the rest goes; true when nothing is left, also when nothing was there
 */
fun File.deleteTree(): Boolean {
    val root = toPath()
    if (!Files.exists(root, LinkOption.NOFOLLOW_LINKS)) return true
    fun delete(path: Path) = try { Files.deleteIfExists(path) } catch (e: IOException) { false }
    // Follows no links unless asked to
    Files.walkFileTree(root, object : SimpleFileVisitor<Path>() {
        override fun visitFile(file: Path, attrs: BasicFileAttributes) = FileVisitResult.CONTINUE.also { delete(file) }
        override fun visitFileFailed(file: Path, e: IOException) = FileVisitResult.CONTINUE.also { delete(file) }
        override fun postVisitDirectory(dir: Path, e: IOException?) = FileVisitResult.CONTINUE.also { delete(dir) }
    })
    return !Files.exists(root, LinkOption.NOFOLLOW_LINKS)
}

/** The files in this folder and all below it (or this file itself), links followed; a folder reached twice, as in a loop of links, is read once. Only the folders [enter] takes are looked in */
fun File.treeFiles(enter: (File) -> Boolean = { true }): Sequence<File> = Sequence {
    val seen = HashSet<String>()
    walkTopDown().onEnter { enter(it) && seen.add(it.canonicalPath) }.filter { it.isFile }.iterator()
}

val File.isLink: Boolean get() = Files.isSymbolicLink(toPath())
