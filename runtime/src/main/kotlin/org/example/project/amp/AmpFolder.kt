/*
 * amie: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the amie authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.example.project.amp

import org.example.project.getDirectory
import java.io.File

/**
 * The AMP folder amie works in (the interpreter, and a JVM program through the library): --amp, else AMIE_AMP_DIR, else the user's data folder
 * (`~/Library/Application Support/amie pilot/AMP` on macOS, `%APPDATA%\amie pilot\AMP` on Windows,
 * `$XDG_DATA_HOME/amie-pilot/AMP` or `~/.local/share/amie-pilot/AMP` elsewhere).
 */
object AmpFolder {
    /** Settles the folder before anything reads it; the models move into AMP/models first */
    fun resolve(chosen: String?): File {
        when {
            chosen != null -> System.setProperty("amie.amp.dir", File(chosen).absolutePath)

            System
                .getenv(
                    "AMIE_AMP_DIR",
                ).isNullOrBlank() && System.getProperty("amie.amp.dir") == null -> System.setProperty("amie.amp.dir", appDataFolder.path)
        }
        val dir = File(getDirectory().toString())
        if (System.getenv("DJL_CACHE_DIR") == null) System.setProperty("DJL_CACHE_DIR", File(dir, "cache/djl").path)
        ModelsMigration.runOnce()
        return dir
    }

    /** The default AMP folder on this machine, in the user's data folder */
    val appDataFolder: File get() {
        val home = System.getProperty("user.home")
        val os = System.getProperty("os.name").lowercase()
        val base =
            when {
                os.contains("mac") -> File(home, "Library/Application Support/amie pilot")
                os.contains("win") -> File(System.getenv("APPDATA") ?: "$home\\AppData\\Roaming", "amie pilot")
                else -> File(System.getenv("XDG_DATA_HOME") ?: "$home/.local/share", "amie-pilot")
            }
        return File(base, "AMP")
    }

    /** The folder in use */
    val dir: File get() = File(getDirectory().toString())
}
