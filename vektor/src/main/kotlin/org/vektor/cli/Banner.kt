/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

import org.example.project.VektorBuild

/** What the prompt opens with, and what --version says */
object Banner {
    val LOGO: List<String> = listOf(
        "▄▄ ▄▄ ▄▄▄▄▄ ▄▄ ▄▄ ▄▄▄▄▄▄ ▄▄▄  ▄▄▄▄",
        "██▄██ ██▄▄  ██▄█▀   ██  ██▀██ ██▄█▄",
        " ▀█▀  ██▄▄▄ ██ ██   ██  ▀███▀ ██ ██",
    )

    const val LICENSE_LINE = "License Apache-2.0: Apache License, Version 2.0 <https://www.apache.org/licenses/LICENSE-2.0>. There is no warranty."

    /** The script compiler's version, the Kotlin a script is written in; the standard library's when it can't be read */
    val kotlinVersion: String =
        runCatching {
            Class.forName("org.jetbrains.kotlin.config.KotlinCompilerVersion").getField("VERSION").get(null) as String
        }.getOrDefault(KotlinVersion.CURRENT.toString())

    /** `vektor 1.0.0 (Kotlin 2.1.0) on OpenJDK 64-Bit Server VM 21.0.5, Mac OS X aarch64` */
    val versionLine: String get() =
        "vektor ${VektorBuild.version} (Kotlin $kotlinVersion) on " +
            "${System.getProperty(
                "java.vm.name",
            )} ${System.getProperty("java.version")}, ${System.getProperty("os.name")} ${System.getProperty("os.arch")}"

    /** The banner, the version line and how to get help, as python's greeting goes */
    fun greeting(): String =
        Style.logo(LOGO) + "\n" + versionLine + "\n" +
            Style.dim(":help  :ui  :api  :docs  :quit")
}
