import org.jetbrains.kotlin.gradle.dsl.JvmTarget

/*
 * The amie interpreter: the engine module (runtime) at a terminal, with no window and nothing of the app on its class
 * path. bin/amie at the repository root builds and runs it; install.sh puts it on the PATH.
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

dependencies {
    implementation(project(":runtime"))
    // Line editing and history at the REPL's prompt
    implementation("org.jline:jline:3.27.1")
    // The bar a conversion shows while it runs (initModOptim, convertMod)
    implementation("me.tongfei:progressbar:0.10.1")
    // The engine's loggers write through slf4j-simple, at the levels Output.install sets
    runtimeOnly(libs.slf4j.simple)
    testImplementation(kotlin("test"))
}

application {
    mainClass = "org.amie.cli.MainKt"
    applicationName = "amie"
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

// The start script Gradle writes takes the java JAVA_HOME or the PATH names, whatever its version; amie needs a 21,
// and jdk.sh finds one first. ./amie at the repository root and install.sh source the same file.
// The learn book (learn/index.html) rides in the jar: :docs copies it to AMP/learn and open it
tasks.processResources {
    from("learn") { into("learn") }
}

tasks.startScripts {
    val jdk = file("jdk.sh")
    inputs.file(jdk)
    doLast {
        val mark = "# Determine the Java command to use to start the JVM."
        unixScript.writeText(unixScript.readText().replace(mark, jdk.readText() + "\n" + mark))
    }
}

tasks.withType<Test>().configureEach {
    useJUnit()
    // Only the test classes: the helpers beside them are not tests
    include("**/*Test.class")
    maxHeapSize = "1g"
    // A folder of its own, never the user's AMP
    environment("AMIE_AMP_DIR", layout.buildDirectory.dir("test-amp").get().asFile.path)
}

jacoco { toolVersion = libs.versions.jacoco.get() }

// ./gradlew coverage: every test of both modules, then one report of what they reached, in amie/build/reports/jacoco,
// checked against leastLinesCovered
tasks.testCodeCoverageReport {
    reports {
        html.required.set(true)
        xml.required.set(true)
        csv.required.set(true)
    }
}
// Fails when the tests of both modules together reach less than this much of the lines: raise it as they reach more
val leastLinesCovered = "0.65".toBigDecimal()
val checkCoverage = tasks.register<JacocoCoverageVerification>("checkCoverage") {
    val report = tasks.testCodeCoverageReport.get()
    dependsOn(report)
    executionData.from(report.executionData)
    classDirectories.from(report.classDirectories)
    sourceDirectories.from(report.sourceDirectories)
    violationRules { rule { limit { counter = "LINE"; minimum = leastLinesCovered } } }
}
tasks.register("coverage") {
    group = "verification"
    description = "Runs the tests of both modules, writes the coverage report and checks it against the least allowed"
    dependsOn(checkCoverage)
}
