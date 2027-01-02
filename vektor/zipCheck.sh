#!/usr/bin/env bash
# Tries a release zip as someone who downloaded it: unpacks it into an empty folder, starts it, looks for the licenses, and
# runs an ExecuTorch program with the libpte_runtime the zip holds (on Windows, where there is none, only the rest).
# Needs a JDK 25, and AmieConversion for the model.pte of its pt2Topte: ~/GitHubRepository/AmieConversion unless a folder is named
# Usage: vektor/zipCheck.sh vektor-v1.2.0.zip [AmieConversion]
set -euo pipefail
[ -f "${1:-}" ] || { echo "usage: zipCheck.sh <vektor zip> [AmieConversion]" >&2; exit 2; }
program="${2:-$HOME/GitHubRepository/AmieConversion}/pt2Topte/model.pte"
[ -f "$program" ] || { echo "zipCheck: no $program; name AmieConversion's folder, with its submodules" >&2; exit 2; }
work=$(mktemp -d)
trap 'rm -rf "$work" || true' EXIT
zip="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
# Git's shell on Windows has no unzip; the JDK's jar keeps no permissions, which only matter elsewhere
if command -v unzip >/dev/null; then unzip -q "$zip" -d "$work"; else (cd "$work" && "$JAVA_HOME/bin/jar" xf "$(cygpath -m "$zip")"); fi
home="$work/vektor"
failed() { echo "zipCheck: $1" >&2; exit 1; }

for file in LICENSE NOTICE sharedLibrariesImport.sh; do [ -f "$home/$file" ] || failed "no $file in the zip"; done
jar=$(ls "$home"/lib/modelrt-*.jar)
# The whole list first: grep -q would close the pipe on unzip, which pipefail takes for a failure
if command -v unzip >/dev/null; then held=$(unzip -Z1 "$jar"); else held=$("$JAVA_HOME/bin/jar" tf "$(cygpath -m "$jar")" | tr -d '\r'); fi
for system in macos-aarch64 linux-x86_64 linux-aarch64; do
    grep -q "^native/$system/libpte_runtime\." <<<"$held" || failed "no ExecuTorch for $system in $(basename "$jar")"
done
# Only that it is there: to run it takes MLX's own environment and a GPU, which a build machine may not have
grep -q '^native/macos-aarch64/libpte_mlx_runtime\.dylib$' <<<"$held" || failed "nothing for the GPU of a Mac (libpte_mlx_runtime) in $(basename "$jar")"
grep -q '^META-INF/licenses/executorch/LICENSE$' <<<"$held" || failed "no ExecuTorch license in $(basename "$jar")"

case "$(uname -s)" in
    Darwin | Linux) ;;
    *) "$home/bin/vektor.bat" --version; echo "zipCheck: the zip works; there is no ExecuTorch for this system"; exit ;;
esac
"$home/bin/vektor" --version
# Its own cache, so that the library is the one in the zip and not one unpacked before
said=$(MODELRT_CACHE_DIR="$work/cache" "$home/bin/vektor" --amp "$work/amp" -c \
    "log(initModelOptimized(File(\"$program\")).run(FloatArray(10) { 1f }))" 2>&1) || { echo "$said"; failed "the program didn't run"; }
echo "$said"
grep -q "\[1, 5\]" <<<"$said" || failed "the program gave no answer"
ls "$work"/cache/native/*/libpte_runtime.* >/dev/null || failed "the library didn't come from the zip"
echo "zipCheck: the zip works, ExecuTorch included"
