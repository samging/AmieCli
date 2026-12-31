rootProject.name = "vektor-cli"

pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        // modelrt (AmieConversion's Kotlin library): `cd AmieConversion/kotlin && ./gradlew publishToMavenLocal`
        mavenLocal {
            content { includeGroup("modelrt") }
        }
        google()
        mavenCentral()
        maven { url = uri("https://jitpack.io") }
    }
}

plugins {
    id("org.gradle.toolchains.foojay-resolver-convention") version "1.0.0"
}

// The engine, and the interpreter on top of it
include(":runtime")
include(":vektor")
