package org.example.project.robustness

import org.example.project.settings.AmpFiles
import org.example.project.util.deleteTree
import org.example.project.util.treeFiles
import java.io.File
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.attribute.PosixFilePermissions
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

/** Folders with symbolic links in them, to the outside and to themselves: nothing outside is touched, and every walk ends */
class FileTreeTest {
    private val home = Files.createTempDirectory("vektor-trees").toFile()
    private val inside = File(home, "amp").apply { mkdirs() }
    private val outside = File(home, "mine").apply { mkdirs() }
    private val precious = File(outside, "weights.bin").apply { writeText("precious") }

    @AfterTest fun clean() { home.deleteTree() }

    private fun link(at: File, to: File) = Files.createSymbolicLink(at.toPath(), to.toPath()).toFile()
    private fun file(at: String, text: String = "x") = File(inside, at).apply { parentFile.mkdirs(); writeText(text) }
    private fun there(file: File) = Files.exists(file.toPath(), LinkOption.NOFOLLOW_LINKS)

    @Test
    fun deletingAFolderLeavesWhatItsLinksPointAt() {
        file("model/a/b/c.txt")
        link(File(inside, "model/linked"), outside)
        link(File(inside, "model/one.bin"), precious)
        assertTrue(File(inside, "model").deleteTree())
        assertFalse(there(File(inside, "model")))
        assertEquals("precious", precious.readText())
    }

    @Test
    fun deletingALinkDeletesTheLinkAlone() {
        val linked = link(File(inside, "model"), outside)
        assertTrue(linked.deleteTree())
        assertTrue(!there(linked) && precious.isFile)
        val dangling = link(File(inside, "gone"), File(home, "never"))
        assertTrue(dangling.deleteTree() && !there(dangling))
        assertTrue(File(inside, "nothing").deleteTree(), "what isn't there is gone already")
    }

    @Test
    fun aFolderThatCantBeEmptiedSaysSo() {
        if (System.getProperty("user.name") == "root" || "posix" !in inside.toPath().fileSystem.supportedFileAttributeViews()) return
        val kept = file("locked/kept.txt").parentFile
        file("free.txt")
        Files.setPosixFilePermissions(kept.toPath(), PosixFilePermissions.fromString("r-xr-xr-x"))
        try {
            assertFalse(inside.deleteTree())
            assertTrue(File(kept, "kept.txt").isFile)
            assertFalse(File(inside, "free.txt").exists(), "the rest goes all the same")
        } finally {
            Files.setPosixFilePermissions(kept.toPath(), PosixFilePermissions.fromString("rwxr-xr-x"))
        }
    }

    @Test
    fun linksInACircleAreWalkedOnce() {
        file("a/one.txt"); file("b/two.txt")
        // Two loops: followed as they come, each level doubles the paths
        for (from in listOf("a", "b")) for (to in listOf("a", "b")) link(File(inside, "$from/to-$to"), File(inside, to))
        link(File(inside, "up"), inside)
        assertEquals(listOf("one.txt", "two.txt"), inside.treeFiles().map { it.name }.sorted().toList())
        assertEquals(2, inside.treeFiles().count(), "and again")
    }

    @Test
    fun aLinkedFolderIsReadOnce() {
        // A model's folder may be links into a download cache: they are followed
        link(File(inside, "cache"), outside)
        assertEquals(listOf(precious.length()), inside.treeFiles().map { it.length() }.toList())
        assertEquals(1, precious.treeFiles().count())
        assertEquals(0, File(home, "never").treeFiles().count())
    }

    @Test
    fun aDeepTreeIsWalkedAndDeleted() {
        val deep = generateSequence(File(inside, "d")) { File(it, "d") }.elementAt(300)
        deep.mkdirs()
        File(deep, "end.txt").writeText("x")
        assertEquals(listOf("end.txt"), inside.treeFiles().map { it.name }.toList())
        assertTrue(inside.deleteTree())
    }

    @Test
    fun emptyFoldersArePrunedAndLinksAreNotEntered() {
        file("full/x.txt")
        File(inside, "e/e/e").mkdirs()
        val theirs = File(outside, "empty").apply { mkdirs() }
        link(File(inside, "linked"), outside)
        link(File(inside, "loop"), inside)
        val removed = AmpFiles.pruneEmptyFolders(inside)
        assertEquals(listOf("e", "e/e", "e/e/e"), removed.map { it.relativeTo(inside).invariantSeparatorsPath }.sorted())
        assertTrue(theirs.isDirectory, "a folder outside is not ours to remove")
        assertTrue(there(File(inside, "linked")) && File(inside, "full/x.txt").isFile)
    }

    @Test
    fun deletingInTheAmpTreePrunesWhatIsLeftEmpty() {
        val only = file("p/q/only.txt")
        assertTrue(AmpFiles.delete(inside, only))
        assertFalse(File(inside, "p").exists())
        link(File(inside, "linked"), outside)
        assertTrue(AmpFiles.delete(inside, File(inside, "linked")))
        assertTrue(precious.isFile)
        assertFalse(AmpFiles.delete(inside, File(inside, "never")))
    }

    @Test
    fun sizesAsTheyAreRead() {
        assertEquals(listOf("0 B", "1023 B", "1.0 KB", "1.5 MB"), listOf(0L, 1023L, 1024L, 1_572_864L).map(AmpFiles::size))
    }
}
