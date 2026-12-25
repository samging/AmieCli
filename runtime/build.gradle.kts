import org.jetbrains.kotlin.gradle.dsl.JvmTarget

/*
 * The engine: the script runtime and everything a script reaches (the models and their store, groups, packages, envs,
 * templates, the Hub imports, the model server, the AMP folder), with no window. The amie interpreter runs on it, as
 * the amie pilot desktop app does in its own repository; nothing here references Compose, Swing or Jewel.
 */
plugins {
    alias(libs.plugins.kotlinJvm)
    alias(libs.plugins.kotlinSerialization)
    `maven-publish`
    jacoco
}

jacoco { toolVersion = libs.versions.jacoco.get() }

// A Java or Kotlin project depends on it as org.amie:amie-runtime (./gradlew :runtime:publishToMavenLocal), its entry
// org.amie.api.AmieModels; modelrt comes from mavenLocal too (AmieConversion/kotlin: ./gradlew publishToMavenLocal)
group = "org.amie"
version = "1.2.0"

java {
    withSourcesJar()
}

publishing {
    publications {
        create<MavenPublication>("runtime") {
            artifactId = "amie-runtime"
            from(components["java"])
        }
    }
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

// One build. modelBuilder trains on ONNX Runtime alone: the BERT encoder runs there and the heads are the engine's own
// Kotlin dense layers, exported as ONNX. TensorFlow 1.15, KotlinDL and JavaCPP are gone (~700 MB of jars, mostly
// natives for other systems). DJL's PyTorch and TensorFlow 2 engines stay as the compatibility loaders: they open and
// run the TorchScript and SavedModel files initMod and importModel are given, and train nothing.

// What scripts and the modules on top see (a Tensor, an ONNX session, a coroutine scope) is api; the rest is the engine's own
dependencies {
    api(libs.kotlin.scripting.jsr223)
    api(libs.kotlin.compiler.embeddable)
    // The script compiler's own API, which the JSR223 engine brings only at run time: the export compiles scripts to
    // classes with it (CompiledScripts), and a compiled bundle carries none of these
    api("org.jetbrains.kotlin:kotlin-scripting-common:${libs.versions.kotlin.get()}")
    api("org.jetbrains.kotlin:kotlin-scripting-jvm:${libs.versions.kotlin.get()}")
    api("org.jetbrains.kotlin:kotlin-scripting-jvm-host:${libs.versions.kotlin.get()}")
    api("org.jetbrains.kotlin:kotlin-scripting-compiler-embeddable:${libs.versions.kotlin.get()}")
    api("org.jetbrains.kotlinx:kotlinx-coroutines-core:${libs.versions.kotlinx.coroutines.get()}")
    api(libs.kotlinx.serialization.json)
    api(libs.okio)
    api("org.slf4j:slf4j-api:${libs.versions.slf4j.get()}")
    // The Hugging Face Hub, GitHub (package jars) and Maven Central are asked with the JDK's own java.net.http
    // The model engines: intent models on ONNX Runtime with the Hub's tokenizers; models from outside (importModel,
    // initMod of AMP/models/imported) as TorchScript on DJL's PyTorch engine, whose natives (40 to 110 MB) are
    // downloaded into ~/.djl.ai on the first use on a machine
    api("com.microsoft.onnxruntime:onnxruntime:1.31.1")
    api("ai.djl.huggingface:tokenizers:0.31.0")
    api("ai.djl:api:0.31.0")
    api("ai.djl.pytorch:pytorch-engine:0.31.0")
    // TensorFlow SavedModels on DJL's TensorFlow 2 engine, natives downloaded on first use (130 to 150 MB)
    api("ai.djl.tensorflow:tensorflow-engine:0.31.0")

    // initModOptim and convertMod: AmieConversion's converters (ONNX -> .pt2 -> .pte + .ptd, CoreML, AOTInductor) and
    // its ExecuTorch runtime, whose native library is bundled in the jar. From mavenLocal (see settings.gradle.kts)
    api("modelrt:modelrt:0.3.2")

    testImplementation(kotlin("test"))
}

// Four JVMs at most: each holds up to 1 GB of heap, and the models outside it
val testForks = providers.gradleProperty("testForks").map { it.toInt() }.orNull ?: (Runtime.getRuntime().availableProcessors() / 2).coerceIn(1, 4)
tasks.withType<Test>().configureEach {
    useJUnit()
    // Only the test classes: their nested enums, fixtures and *Kt files are not tests
    include("**/*Test.class")
    maxHeapSize = "1g"
    // The classes run side by side, each JVM on an AMP folder of its own; -PtestForks=1 runs them one after another
    maxParallelForks = testForks
    // modelrt's ExecuTorch runtime calls its native library through java.lang.foreign
    jvmArgs("--enable-native-access=ALL-UNNAMED")
    // Conversions of the tests are cached apart from the user's ~/.cache/modelrt
    environment("MODELRT_CACHE_DIR", layout.buildDirectory.dir("test-modelrt-cache").get().asFile.path)
    // A folder of its own, never the user's AMP: a new one for each JVM (AmpDirectory.kt puts its worker's number in)
    val amp = layout.buildDirectory.dir("test-amp").get().asFile
    environment("AMIE_AMP_DIR", "${amp.path}/{worker}")
    doFirst { amp.deleteRecursively() }
    // AmieModels runs only from an installed interpreter; its tests run it from the build
    systemProperty("amie.library.anywhere", "true")
    // The opt-in tests read these when they are set: AMIE_MODELS_DIR a folder with the bge encoder in bge/ (an intent
    // model is built and opened on it), AMIE_TEST_TORCHSCRIPT a .pt file, AMIE_TEST_SAVEDMODEL a SavedModel folder and
    // AMIE_TEST_HF_REPO a small ONNX repo of huggingface.co to import, open and check (HF_TOKEN goes along for a gated one)
    listOf("AMIE_MODELS_DIR", "AMIE_TEST_TORCHSCRIPT", "AMIE_TEST_SAVEDMODEL", "AMIE_TEST_HF_REPO", "HF_TOKEN", "MODELRT_ROOT").forEach { name ->
        System.getenv(name)?.let { environment(name, it) }
    }
}
