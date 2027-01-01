#!/usr/bin/env bash
# Puts AmieConversion, the converters initModelOptimized and convertModel use, into vektor's add-on folder:
# ${XDG_DATA_HOME:-~/.local/share}/vektor/addOn/converters. Cloned the first time, brought up to date after, with
# its submodules (AOTI4onnx, pt2Topte, pt2ToMlmodel). VEKTOR_CONVERTORS_URL clones from elsewhere, a local checkout too.
#
# install.sh runs it as a process of its own, and a failure here is a warning only: vektor runs without the
# converters (initModelOptimized then runs a model on ONNX Runtime and says why). They are installed, which takes about
# 1.3 GB of Python packages (1.9 GB on a Mac, with CoreML's), only when asked: --envs has AmieConversion's setupEnvs.sh run the script each
# converter's installer.txt names, side by side, and convert a small model with the result. It needs uv. On a Mac with Apple
# silicon that is llm2mlx too, another 1.3 GB, with which --gpu runs text models on MLX.
#
# Usage: sharedLibrariesImport.sh [--envs]
set -u

envs=no
case "${1:-}" in
    "") ;;
    --envs) envs=yes ;;
    *) echo "sharedLibrariesImport: unknown option $1 (--envs)" >&2; exit 2 ;;
esac

ADDON_BASE="${XDG_DATA_HOME:-$HOME/.local/share}/vektor/addOn"
ADDON_DIR="$ADDON_BASE/converters"
# Converters an earlier version installed stay where they are: their Python environments can't be moved
former="${XDG_DATA_HOME:-$HOME/.local/share}/amie/addOn/amieConvertor"
if [ ! -e "$ADDON_DIR" ] && [ -d "$former/.git" ]; then ADDON_DIR="$former"; fi
CONVERTORS_URL="${VEKTOR_CONVERTORS_URL:-https://github.com/samging/AmieConversion.git}"

if ! command -v git >/dev/null 2>&1; then
    echo "sharedLibrariesImport: git isn't installed, so the converters weren't fetched into $ADDON_DIR" >&2
    exit 1
fi
mkdir -p "$(dirname "$ADDON_DIR")"

if [ -d "$ADDON_DIR/.git" ]; then
    echo "Updating the converters in $ADDON_DIR..." >&2
    if ! git -C "$ADDON_DIR" pull --ff-only --quiet; then
        echo "sharedLibrariesImport: $ADDON_DIR wasn't updated: it has changes of its own, or its branch went another way" >&2
    fi
elif [ -e "$ADDON_DIR" ]; then
    echo "sharedLibrariesImport: $ADDON_DIR exists and isn't a clone of the converters; move it away and run this again" >&2
    exit 1
else
    echo "Fetching the converters into $ADDON_DIR..." >&2
    if ! git clone --quiet "$CONVERTORS_URL" "$ADDON_DIR"; then
        echo "sharedLibrariesImport: the converters couldn't be cloned from $CONVERTORS_URL" >&2
        rm -rf "$ADDON_DIR"
        exit 1
    fi
fi

# Puts back the files deleted from the submodules, staged or not: an update brings back only those that changed between its two
# commits. A file that is there, edited or not, is left as it is
restore() {
    local name dir file
    for name in AOTI4onnx pt2Topte pt2ToMlmodel; do
        dir="$ADDON_DIR/$name"
        [ -e "$dir/.git" ] && git -C "$dir" rev-parse --quiet --verify HEAD >/dev/null || continue
        git -C "$dir" ls-tree -r -z --name-only HEAD | while IFS= read -r -d '' file; do
            [ -e "$dir/$file" ] || [ -L "$dir/$file" ] || printf '%s\0' "$file"
        done | (
            IFS= read -r -d '' file || exit 0
            echo "Restoring the files of $name..." >&2
            { printf '%s\0' "$file"; cat; } | git -C "$dir" --literal-pathspecs checkout --quiet HEAD --pathspec-from-file=- --pathspec-file-nul
        ) || exit 1
    done
}
restore
if ! git -C "$ADDON_DIR" submodule update --init --recursive --quiet; then
    echo "sharedLibrariesImport: a submodule of the converters couldn't be brought to its commit (not pushed yet, or files edited there, see above):" >&2
    git -C "$ADDON_DIR" submodule status >&2 || true
    exit 1
fi
restore

# installerGlobal.json, by which vektor finds the converters, says what is there now; the one fetched is right unless something
# was moved, so a machine without Python loses nothing
for python in "$ADDON_DIR"/*/.venv/bin/python "$ADDON_DIR"/*/venv/bin/python "$(command -v python3)"; do
    if [ -x "$python" ]; then
        "$python" -E -s "$ADDON_DIR/updateGlobalPaths.py" --sync >&2 || echo "sharedLibrariesImport: $ADDON_DIR/installerGlobal.json wasn't updated (above)" >&2
        break
    fi
done

if [ "$envs" = yes ]; then
    # CoreML is the Mac's
    converters="AOTI4onnx pt2Topte"
    [ "$(uname -s)" = Darwin ] && converters="$converters pt2ToMlmodel"
    # MLX, for --gpu, is for Apple silicon only. Asked of the processor: under Rosetta uname says x86_64
    if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then converters="$converters llm2mlx"; fi
    # shellcheck disable=SC2086
    bash "$ADDON_DIR/setupEnvs.sh" $converters || exit 1
    echo "The converters are installed in $ADDON_DIR." >&2
elif [ ! -x "$ADDON_DIR/AOTI4onnx/.venv/bin/python" ] || [ ! -x "$ADDON_DIR/pt2Topte/.venv/bin/python" ]; then
    echo "The converters are in $ADDON_DIR, not installed yet: initModelOptimized converts with Python environments of about 1.3 GB (1.9 GB on a Mac, with CoreML's). To make them: bash $0 --envs" >&2
else
    echo "The converters are in $ADDON_DIR." >&2
fi
