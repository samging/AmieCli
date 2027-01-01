#!/usr/bin/env bash
set -euo pipefail

setupModulesPath="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$setupModulesPath/setupModules.sh"


provisioned() (
    consoleLog -S "$VEKTOR_DIR" "VEKTOR_DIR"
    cd "$VEKTOR_DIR" || return 1
    consoleLog bin/vektor examples/aoti-vector/compare.kts
)

provisionedLibraryApi() (
    consoleLog -S "$VEKTOR_DIR" "VEKTOR_DIR"
    cd "$VEKTOR_DIR" || return 1

    local onnx_file
    onnx_file="$(find "examples/aoti-vector" -maxdepth 1 -name '*.onnx' | head -n 1)"
    consoleLog -S "$onnx_file" "Model"

    cat << EOF > /tmp/test_aoti_default.kts
val modelPath = "$onnx_file"

val defaultMod = initModel(modelPath)
println("Default runtime answer: " + defaultMod.answer("0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8"))

val pteMod = initModelOptimized(modelPath)
println("ExecuTorch answer:      " + pteMod.answer("0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8"))
EOF

    consoleLog bin/vektor /tmp/test_aoti_default.kts
)

resolve_vektor_dir() {
    local candidate="${1:-}"
    if [[ -n "$candidate" && -x "$candidate/bin/vektor" ]]; then
        (cd "$candidate" && pwd -P)
    elif [[ -n "${VEKTOR_DIR:-}" && -x "$VEKTOR_DIR/bin/vektor" ]]; then
        (cd "$VEKTOR_DIR" && pwd -P)
    elif [[ -x "$PWD/bin/vektor" ]]; then
        pwd -P
    elif command -v vektor >/dev/null 2>&1; then
        (cd "$(dirname "$(command -v vektor)")/.." && pwd -P)
    elif [[ -x "$SCRIPT_DIR/../vektorCli/bin/vektor" ]]; then
        (cd "$SCRIPT_DIR/../vektorCli" && pwd -P)
    fi
}

run() {
    local vektorCliPath="${1:-}"

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
    LOG_FILE="${LOG_FILE:-/tmp/aoti-setup.log}"
    VEKTOR_DIR="$(resolve_vektor_dir "$vektorCliPath" || true)"

    writeLog "INFO" "SCRIPT_DIR: $SCRIPT_DIR"

    export AOTI_FFI_LIB="$SCRIPT_DIR/onnx_aoti/kotlin/src/main/resources/native/macos-aarch64/libaoti_ffi.dylib"
    export AOTI_PYTHON="$SCRIPT_DIR/env/bin/python"
    export AOTI_COMPILER_SCRIPT="$SCRIPT_DIR/onnx_aoti/onnx_aoti.py"

    provisioned
    provisionedLibraryApi
}

run "$@"
