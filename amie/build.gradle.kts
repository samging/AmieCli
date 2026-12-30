import org.jetbrains.kotlin.gradle.dsl.JvmTarget

/*
 * The vektor interpreter: the engine module (runtime) at a terminal, with no window and nothing of the app on its class
 * path. bin/vektor at the repository root builds and runs it; install.sh puts it on the PATH.
 */
plugins {
    alias(libs.plugins.kotlinJvm)
    application
    // Coverage of both modules in one report: ./gradlew coverage
    `jacoco-report-aggregation`
}

java {
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(25))
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_25)
    }
}

// The interpreter's version
val amieVersion = "1.2.0"

// The Maven repository of the library (runtime's libraryRepo), which goes into the distribution as repo/
val libraryRepo = configurations.create("libraryRepo") {
    isCanBeConsumed = false
    isCanBeResolved = true
}
// What a program that uses the library runs with: the rest of the class path is the interpreter's own
val libraryRuntime = configurations.create("libraryRuntime") {
    isCanBeConsumed = false
    isCanBeResolved = true
    attributes {
        attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
        attribute(LibraryElements.LIBRARY_ELEMENTS_ATTRIBUTE, objects.named(LibraryElements.JAR))
    }
}

dependencies {
    implementation(project(":runtime"))
    libraryRepo(project(path = ":runtime", configuration = "libraryRepoElements"))
    libraryRuntime(project(":runtime"))
    // The engine keeps its own dependencies to itself; these two the interpreter's code calls as well
    implementation("modelrt:modelrt:0.3.5")
    // Line editing and history at the REPL's prompt
    implementation("org.jline:jline:3.27.1")
    // The engine's loggers write through slf4j-simple, at the levels Output.install sets, into the log (NativeOutput)
    implementation("org.slf4j:slf4j-api:${libs.versions.slf4j.get()}")
    runtimeOnly(libs.slf4j.simple)
    testImplementation(kotlin("test"))
    // getDirectory() answers an okio path
    testImplementation(libs.okio)
}

application {
    mainClass = "org.amie.cli.MainKt"
    applicationName = "vektor"
    applicationDefaultJvmArgs = listOf(
        "-Damie.version=$amieVersion",
        "-Djava.awt.headless=true",
        // The heap may grow to 35% of the machine's RAM, as the app's; the encoders load outside it
        "-XX:MaxRAMPercentage=35",
        "--add-opens=java.base/java.lang=ALL-UNNAMED",
        // The AOTI runtime calls its native library through java.lang.foreign
        "--enable-native-access=ALL-UNNAMED",
        // The Kotlin script compiler calls sun.misc.Unsafe, which the JDK warns about on every start; this allows it
        "--sun-misc-unsafe-memory-access=allow",
    ) + (System.getenv("AMIE_JVM_ARGS")?.split(' ')?.filter { it.isNotBlank() } ?: emptyList())
}

// The start script Gradle writes takes the java JAVA_HOME or the PATH names, whatever its version; vektor needs a 25,
// and jdk.sh finds one first. ./vektor at the repository root and install.sh source the same file.
// The learn book (learn/index.html) rides in the jar: :docs copies it to AMP/learn and open it
tasks.processResources {
    from("learn") { into("learn") }
}

//
// lib/ holds the library and what it runs with, and lib/cli what is the interpreter's alone (its commands, the line
// editor, the logger): a program that puts the jars of `vektor lib` on its classpath gets no second logger or terminal
val libraryJars = libraryRuntime.elements.map { files -> files.map { it.asFile.name }.toSet() }
tasks.startScripts {
    val jdk = file("jdk.sh")
    inputs.file(jdk)
    val library = libraryJars
    inputs.property("libraryJars", library)
    val all = classpath!!.elements.map { files -> files.map { it.asFile.name } }
    doLast {
        val mark = "# Determine the Java command to use to start the JVM."
        val own = all.get().filter { it !in library.get() }
        fun moved(script: String, from: String, to: String) = own.fold(script) { text, jar ->
            check(from + jar in text) { "the start script names no $jar" }
            text.replace(from + jar, to + jar)
        }
        unixScript.writeText(moved(unixScript.readText(), "\$APP_HOME/lib/", "\$APP_HOME/lib/cli/").replace(mark, jdk.readText() + "\n" + mark))
        windowsScript.writeText(moved(windowsScript.readText(), "%APP_HOME%\\lib\\", "%APP_HOME%\\lib\\cli\\"))
        // The command's name before it was vektor: builds and scripts that call it go on working
        unixScript.copyTo(unixScript.resolveSibling("amie"), overwrite = true)
        windowsScript.copyTo(windowsScript.resolveSibling("amie.bat"), overwrite = true)
    }
}

distributions {
    main {
        // The folder builds name to reach repo/, so it keeps its name
        distributionBaseName = "amie"
        contents {
            from(libraryRepo) { into("repo") }
            from(rootProject.files("LICENSE", "NOTICE"))
            // Fetches the converters, which a release zip has no install.sh for
            from("sharedLibrariesImport.sh")
        }
    }
}
// Said to each task and not to the distribution's contents, whose jars come from a spec of the application plugin's own
listOf(tasks.installDist, tasks.distZip, tasks.distTar).forEach { task ->
    task.configure {
        val library = libraryJars
        inputs.property("libraryJars", library)
        eachFile {
            val folder = relativePath.parent
            if (folder.lastName == "lib" && name.endsWith(".jar") && name !in library.get()) relativePath = folder.append(false, "cli").append(true, name)
        }
    }
}

// Four JVMs at most: each holds up to 1 GB of heap, and the models outside it
val testForks = providers.gradleProperty("testForks").map { it.toInt() }.orNull ?: (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4)
tasks.withType<Test>().configureEach {
    useJUnit()
    // Only the test classes: the helpers beside them are not tests
    include("**/*Test.class")
    maxHeapSize = "1g"
    // The classes run side by side, each JVM on an AMP folder of its own; -PtestForks=1 runs them one after another
    maxParallelForks = testForks
    // A folder of its own, never the user's AMP: a new one for each JVM (AmpDirectory.kt puts its worker's number in)
    val amp = layout.buildDirectory.dir("test-amp").get().asFile
    environment("AMIE_AMP_DIR", "${amp.path}/{worker}")
    doFirst { amp.deleteRecursively() }
}

jacoco { toolVersion = libs.versions.jacoco.get() }

// ./gradlew coverage: every test of both modules, then one report of what they reached, in amie/build/reports/jacoco,
// checked against leastLinesCovered and leastBranchesCovered
tasks.testCodeCoverageReport {
    reports {
        html.required.set(true)
        xml.required.set(true)
        csv.required.set(true)
    }
}
// Fails when the tests of both modules together reach less than this much of the lines or branches: raise them as they reach more
val leastLinesCovered = "0.80".toBigDecimal()
val leastBranchesCovered = "0.56".toBigDecimal()
val checkCoverage = tasks.register<JacocoCoverageVerification>("checkCoverage") {
    val report = tasks.testCodeCoverageReport.get()
    dependsOn(report)
    executionData.from(report.executionData)
    classDirectories.from(report.classDirectories)
    sourceDirectories.from(report.sourceDirectories)
    violationRules {
        rule {
            limit { counter = "LINE"; minimum = leastLinesCovered }
            limit { counter = "BRANCH"; minimum = leastBranchesCovered }
        }
    }
}
tasks.register("coverage") {
    group = "verification"
    description = "Runs the tests of both modules, writes the coverage report and checks it against the least allowed"
    dependsOn(checkCoverage)
}
