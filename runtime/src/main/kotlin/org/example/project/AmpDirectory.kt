package org.example.project

import okio.Path
import okio.Path.Companion.toOkioPath
import java.io.File

/**
 * The AMP folder, where everything the app writes lives. A packaged app and a Gradle run (`./gradlew :desktopApp:run`)
 * both have the app's resources folder (`compose.application.resources.dir`, which the run task passes too), so both
 * keep AMP in the user's application-data folder (`~/Library/Application Support/Vektor/AMP` on macOS,
 * `%APPDATA%\Vektor\AMP` on Windows, `$XDG_DATA_HOME/vektor/AMP` or `~/.local/share/vektor/AMP`
 * elsewhere), seeded on the first start from the `AMP/` folder shipped in the app's resources (made from
 * `vektorApplication/desktopApp/AMP/`). Started without that folder, such as `MainKt` run straight from the IDE, it
 * keeps `AMP/` in the working directory instead.
 * `VEKTOR_AMP_DIR` names another folder in every case; the tests point it at `build/test-amp`. The `vektor.amp.dir` system
 * property does the same where the environment is not the program's to set: a bundle's runner uses it for its own AMP.
 * `{worker}` in either is the number of the Gradle test worker, so tests run side by side in folders of their own.
 */
fun getDirectory(): Path = ampDirectory.toOkioPath()

/** AMP in the user's application-data folder; the one an earlier version made there goes on being used */
internal fun appDataAmp(
    home: String = System.getProperty("user.home"), os: String = System.getProperty("os.name").lowercase(), read: (String) -> String? = System::getenv,
): File {
    fun amp(folder: String, share: String) = when {
        os.contains("mac") -> File(home, "Library/Application Support/$folder/AMP")
        os.contains("win") -> File(read("APPDATA") ?: "$home\\AppData\\Roaming", "$folder/AMP")
        else -> File(read("XDG_DATA_HOME") ?: "$home/.local/share", "$share/AMP")
    }
    return FormerName.or(amp("Vektor", "vektor"), amp("amie pilot", "amie-pilot"))
}

private val ampDirectory: File by lazy {
    val override = (FormerName.env("AMP_DIR") ?: System.getProperty("vektor.amp.dir"))
        ?.replace("{worker}", System.getProperty("org.gradle.test.worker") ?: "0")?.let(::File)
    val resources = System.getProperty("compose.application.resources.dir")?.let(::File)
    val dir = when {
        override != null -> override
        resources == null -> File(System.getProperty("user.dir"), "AMP")
        else -> {
            appDataAmp()
        }
    }
    if (!dir.isDirectory) {
        dir.mkdirs()
        // First start with the app's resources (a packaged app or a Gradle run): the shipped AMP (backend address,
        // plugin dir, sample data) is copied in once
        val seed = resources?.let { File(it, "AMP") }
        if (seed != null && seed.isDirectory) runCatching { seed.copyRecursively(dir, overwrite = false) }
    }
    dir
}
