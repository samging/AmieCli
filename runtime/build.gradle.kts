import org.jetbrains.kotlin.gradle.dsl.JvmTarget

/*
 * The engine: the script runtime and everything a script reaches (the models and their store, groups, packages, envs,
 * templates, the Hub imports, the model server, the AMP folder), with no window. The vektor interpreter runs on it, as
 * the Vektor desktop app does in its own repository; nothing here references Compose, Swing or Jewel.
 */
plugins {
    alias(libs.plugins.kotlinJvm)
    alias(libs.plugins.kotlinSerialization)
    `maven-publish`
    jacoco
}

jacoco { toolVersion = libs.versions.jacoco.get() }

// A Java or Kotlin project depends on it as org.vektor:vektor-runtime, from the Maven repository an install carries (repo/,
// see libraryRepo below and vektor/build.gradle.kts), its entry the package vektor
group = "org.vektor"
version = "1.2.0"

java {
    withSourcesJar()
}

publishing {
    publications {
        create<MavenPublication>("runtime") {
            artifactId = "vektor-runtime"
            from(components["java"])
            pom {
                name = "Vektor"
                description = "Trains, opens, groups and serves neural network models from Kotlin and Java, on your own machine"
                url = "https://github.com/samging/AmieCli"
                licenses { license { name = "Apache-2.0"; url = "https://www.apache.org/licenses/LICENSE-2.0" } }
                developers { developer { id = "samging" } }
                scm { url = "https://github.com/samging/AmieCli"; connection = "scm:git:https://github.com/samging/AmieCli.git" }
            }
        }
    }
    repositories {
        maven {
            name = "library"
            url = uri(layout.buildDirectory.dir("library-repo"))
        }
    }
}

// The library as a Maven repository: vektor-runtime with its POM, and modelrt, which no public repository has. Its other
// dependencies are Maven Central's, so a program's build settles their versions with its own
// install.sh reads the version off this line
val modelrt = "modelrt:modelrt:0.3.9"
val modelrtFiles = configurations.detachedConfiguration(dependencies.create(modelrt)).apply { isTransitive = false }
val clearLibraryRepo = tasks.register<Delete>("clearLibraryRepo") { delete(layout.buildDirectory.dir("library-repo")) }
tasks.withType<PublishToMavenRepository>().configureEach { dependsOn(clearLibraryRepo) }
val libraryRepo = tasks.register<Sync>("libraryRepo") {
    description = "The Maven repository an install carries for the programs that use vektor as a library"
    dependsOn("publishRuntimePublicationToLibraryRepository")
    from(layout.buildDirectory.dir("library-repo"))
    // The jar's folder in the local Maven repository has its POM and Gradle's metadata beside it
    from(modelrtFiles.elements.map { files -> files.single().asFile.parentFile }) {
        include("modelrt-*")
        into(modelrt.replace(':', '/'))
    }
    into(layout.buildDirectory.dir("install-repo"))
}
val libraryRepoElements = configurations.create("libraryRepoElements") {
    isCanBeConsumed = true
    isCanBeResolved = false
}
artifacts { add(libraryRepoElements.name, libraryRepo) }

// The license asks that both go wherever the library does
tasks.jar { from(rootProject.files("LICENSE", "NOTICE")) { into("META-INF") } }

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
// run the TorchScript and SavedModel files initModel and importModel are given, and train nothing.

// Only the library itself is offered to who depends on it: api is what its own signatures name, and everything else is
// implementation, there at run time and never on a program's compile classpath. No web framework belongs here
dependencies {
    api("org.jetbrains.kotlinx:kotlinx-coroutines-core:${libs.versions.kotlinx.coroutines.get()}")
    api(libs.kotlinx.serialization.json)

    implementation(libs.kotlin.scripting.jsr223)
    implementation(libs.kotlin.compiler.embeddable)
    // The script compiler's own API, which the JSR223 engine brings only at run time: the export compiles scripts to
    // classes with it (CompiledScripts), and a compiled bundle carries none of these
    implementation("org.jetbrains.kotlin:kotlin-scripting-common:${libs.versions.kotlin.get()}")
    implementation("org.jetbrains.kotlin:kotlin-scripting-jvm:${libs.versions.kotlin.get()}")
    implementation("org.jetbrains.kotlin:kotlin-scripting-jvm-host:${libs.versions.kotlin.get()}")
    implementation("org.jetbrains.kotlin:kotlin-scripting-compiler-embeddable:${libs.versions.kotlin.get()}")
    implementation(libs.okio)
    implementation("org.slf4j:slf4j-api:${libs.versions.slf4j.get()}")
    // The Hugging Face Hub, GitHub (package jars) and Maven Central are asked with the JDK's own java.net.http
    // The model engines: intent models on ONNX Runtime with the Hub's tokenizers; models from outside (importModel,
    // initModel of AMP/models/imported) as TorchScript on DJL's PyTorch engine, whose natives (40 to 110 MB) are
    // downloaded into ~/.djl.ai on the first use on a machine
    // A program that uses the library sees ONNX Runtime's OnnxTensor, which run() takes and gives
    api("com.microsoft.onnxruntime:onnxruntime:1.31.1")
    implementation("ai.djl.huggingface:tokenizers:0.31.0")
    implementation("ai.djl:api:0.31.0")
    implementation("ai.djl.pytorch:pytorch-engine:0.31.0")
    // TensorFlow SavedModels on DJL's TensorFlow 2 engine, natives downloaded on first use (130 to 150 MB)
    implementation("ai.djl.tensorflow:tensorflow-engine:0.31.0")

    // initModelOptimized and convertModel: AmieConversion's converters (ONNX -> .pt2 -> .pte + .ptd, CoreML, AOTInductor) and
    // its ExecuTorch runtime, whose native library is bundled in the jar. From mavenLocal (see settings.gradle.kts)
    implementation(modelrt)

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
    environment("VEKTOR_AMP_DIR", "${amp.path}/{worker}")
    doFirst { amp.deleteRecursively() }
    // The opt-in tests read these when they are set: VEKTOR_MODELS_DIR a folder with the bge encoder in bge/ (an intent
    // model is built and opened on it), VEKTOR_TEST_TORCHSCRIPT a .pt file, VEKTOR_TEST_SAVEDMODEL a SavedModel folder and
    // VEKTOR_TEST_HF_REPO a small ONNX repo of huggingface.co to import, open and check (HF_TOKEN goes along for a gated one)
    listOf("VEKTOR_MODELS_DIR", "VEKTOR_TEST_TORCHSCRIPT", "VEKTOR_TEST_SAVEDMODEL", "VEKTOR_TEST_HF_REPO", "VEKTOR_TEST_GGUF", "VEKTOR_TEST_PICTURE_GGUF", "VEKTOR_TEST_PICTURE", "VEKTOR_TEST_PICTURE_SAYS", "HF_TOKEN", "MODELRT_ROOT", "VEKTOR_TEST_GPU").forEach { name ->
        System.getenv(name)?.let { environment(name, it) }
    }
    // -PwebgpuLib=<file>: the GPU tests with ONNX Runtime's WebGPU plugin, on a Mac too, where it is built in
    providers.gradleProperty("webgpuLib").orNull?.let { systemProperty("vektor.webgpu.lib", it) }
    // -PwebgpuVirtual: a GPU that Windows doesn't report, its software one
    if (providers.gradleProperty("webgpuVirtual").isPresent) systemProperty("vektor.webgpu.virtual", "true")
}
