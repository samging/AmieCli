#!/usr/bin/env bash
# Proves that a program ships vektor as any other library: builds a small one against the install that
# ./gradlew :vektor:installDist left, moves its own install (bin and lib) to another folder and runs it from there
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
repo="$root/vektor/build/install/vektor/repo"
[ -d "$repo" ] || { echo "bundledProgram.sh: run ./gradlew :vektor:installDist first" >&2; exit 1; }
# A path java understands on Windows too, where the shell's own doesn't mean anything to it
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/runtime/build.gradle.kts")
kotlin=$(sed -n 's/^kotlin = "\(.*\)"/\1/p' "$root/gradle/libs.versions.toml")
work=$(mktemp -d)
# Windows may hold a file of it a moment longer
trap 'rm -rf "$work" || true' EXIT
mkdir -p "$work/program/src/main/kotlin" "$work/elsewhere"
cat > "$work/program/settings.gradle.kts" <<'END'
rootProject.name = "program"
END
cat > "$work/program/build.gradle.kts" <<END
plugins { kotlin("jvm") version "$kotlin"; application }
repositories { maven(uri("file:///$(native "$repo" | sed 's|^/||')")); mavenCentral() }
dependencies { implementation("org.vektor:vektor-runtime:$version") }
application { mainClass = "MainKt"; applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED") }
END
cat > "$work/program/src/main/kotlin/Main.kt" <<'END'
import vektor.withInterpreter
import java.io.File

fun main(args: Array<String>) {
    vektor.useAmp(File(args[0]))
    withInterpreter { log("the interpreter runs") }
    println("bundled: ${vektor.sessions().size} sessions open, no install: ${vektor.home() == null}")
}
END
# A program on Java 25 is built with Gradle 9; this repository's own wrapper is an older one
mkdir -p "$work/program/gradle/wrapper"
cp "$root/gradlew" "$work/program/"
cp "$root/gradle/wrapper/gradle-wrapper.jar" "$work/program/gradle/wrapper/"
sed 's/gradle-[0-9.]*-bin/gradle-9.2.0-bin/' "$root/gradle/wrapper/gradle-wrapper.properties" > "$work/program/gradle/wrapper/gradle-wrapper.properties"
(cd "$work/program" && sh gradlew installDist -q --console=plain --no-daemon)
mv "$work/program/build/install/program" "$work/elsewhere/program"
rm -rf "$work/program" || true
said=$(sh "$work/elsewhere/program/bin/program" "$(native "$work/amp")")
echo "$said"
grep -q "bundled: 0 sessions open, no install: true" <<<"$said"
