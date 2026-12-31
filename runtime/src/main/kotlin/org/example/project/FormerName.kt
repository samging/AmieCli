package org.example.project

import java.io.File

/**
 * What an earlier version left on a machine under the name the program had then, so that nobody's models, settings or
 * packages are lost to the new one. Nothing is moved, and nothing new is written under the old name.
 */
object FormerName {
    /** The environment variable VEKTOR_[name], else what the earlier name of it says; null when neither says anything */
    fun env(name: String, read: (String) -> String? = System::getenv): String? =
        listOf("VEKTOR_$name", "AMIE_$name").firstNotNullOfOrNull { key -> read(key)?.takeIf { it.isNotBlank() } }

    /** [now], or [before] on a machine that has only that one */
    fun or(now: File, before: File): File = if (!now.exists() && before.exists()) before else now

    /** Where a package jar made for an earlier version keeps what it says about itself */
    internal val PACKAGE_FILES = listOf("META-INF/amie/package.json", "amie-package.json")

    /** The interface packages fulfilled then, by its simple name: each package brings its own */
    internal const val PACKAGE_INTERFACE = "AmiePackage"

    /** The system properties a package made then reads: vektor.package.config is amie.package.config to it */
    internal fun property(name: String): String = name.replaceFirst("vektor.", "amie.")

    /** The marker lines of a model card written then */
    internal fun marker(line: String): String = line.replaceFirst("vektor:model-card", "amie:model-card")
}
