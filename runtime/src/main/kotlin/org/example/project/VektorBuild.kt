package org.example.project

/** Which build of the app this is: its version and when it was built. There is one build, with no TensorFlow 1.15 or KotlinDL */
object VektorBuild {
    /** Every build is the one that was called lightweight: kept for code that still asks */
    @Deprecated("There is one build now, with no TensorFlow 1.15 or KotlinDL; this is always true")
    val lightweight: Boolean = true
    // Set by the build's launcher (-Dvektor.version=1.0.0), the packages' version; a run with no launcher says dev
    val version: String = System.getProperty("vektor.version")?.takeIf { it.isNotBlank() } ?: "dev"
    /** When the app's code was built: its jar's time, or the class's when it runs from classes */
    val builtAt: java.time.Instant? by lazy {
        runCatching {
            val at = java.io.File(VektorBuild::class.java.protectionDomain.codeSource.location.toURI())
            val file = if (at.isDirectory) java.io.File(at, "org/example/project/VektorBuild.class") else at
            file.takeIf { it.exists() }?.let { java.time.Instant.ofEpochMilli(it.lastModified()) }
        }.getOrNull()
    }
}
