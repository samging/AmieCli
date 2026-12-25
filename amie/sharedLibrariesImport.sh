#!/usr/bin/env bash
# Puts AmieConversion, the converters initModOptim and convertMod use, into amie's add-on folder:
# ${XDG_DATA_HOME:-~/.local/share}/amie/addOn/amieConvertor. Cloned the first time, brought up to date after, with
# its submodules (AOTI4onnx, pt2Topte, pt2ToMlmodel). AMIE_CONVERTORS_URL clones from elsewhere, a local checkout too.
#
# install.sh runs it as a process of its own, and a failure here is a warning only: amie runs without the
# converters (initModOptim then runs a model on ONNX Runtime and says why). The converters' Python environments
# are made only when asked: --envs makes the two initModOptim needs (about 1.3 GB) and converts a small model with them.
#
# Usage: sharedLibrariesImport.sh [--envs]
set -u

envs=no
case "${1:-}" in
    "") ;;
    --envs) envs=yes ;;
    *) echo "sharedLibrariesImport: unknown option $1 (--envs)" >&2; exit 2 ;;
esac

ADDON_BASE="${XDG_DATA_HOME:-$HOME/.local/share}/amie/addOn"
ADDON_DIR="$ADDON_BASE/amieConvertor"
CONVERTORS_URL="${AMIE_CONVERTORS_URL:-https://github.com/samging/AmieConversion.git}"

if ! command -v git >/dev/null 2>&1; then
    echo "sharedLibrariesImport: git isn't installed, so the converters weren't fetched into $ADDON_DIR" >&2
    exit 1
fi
mkdir -p "$ADDON_BASE"

if [ -d "$ADDON_DIR/.git" ]; then
    echo "Updating the converters in $ADDON_DIR..." >&2
    if ! git -C "$ADDON_DIR" pull --ff-only --quiet; then
        echo "sharedLibrariesImport: $ADDON_DIR wasn't updated: it has changes of its own, or its branch went another way" >&2
    fi
elif [ -e "$ADDON_DIR" ]; then
    echo "sharedLibrariesImport: $ADDON_DIR exists and isn't a clone of the converters; move it away and run install.sh again" >&2
    exit 1
else
    echo "Fetching the converters into $ADDON_DIR..." >&2
    if ! git clone --quiet "$CONVERTORS_URL" "$ADDON_DIR"; then
        echo "sharedLibrariesImport: the converters couldn't be cloned from $CONVERTORS_URL" >&2
        rm -rf "$ADDON_DIR"
        exit 1
    fi
fi

if ! git -C "$ADDON_DIR" submodule update --init --recursive --quiet; then
    echo "sharedLibrariesImport: a submodule of the converters couldn't be fetched (its commit may not be pushed yet):" >&2
    git -C "$ADDON_DIR" submodule status >&2 || true
    exit 1
fi
# A submodule left with none of its files (all of them deleted, its commit the right one) isn't filled by an update.
# One with any file of its own is left as it is
for name in AOTI4onnx pt2Topte pt2ToMlmodel; do
    if [ -e "$ADDON_DIR/$name/.git" ] && [ -z "$(find "$ADDON_DIR/$name" -mindepth 1 -maxdepth 1 ! -name .git)" ]; then
        echo "Restoring the files of $name..." >&2
        git -C "$ADDON_DIR/$name" checkout --quiet --force HEAD || exit 1
    fi
done

if [ "$envs" = yes ]; then
    bash "$ADDON_DIR/setupEnvs.sh" AOTI4onnx pt2Topte || exit 1
elif [ ! -x "$ADDON_DIR/AOTI4onnx/.venv/bin/python" ] || [ ! -x "$ADDON_DIR/pt2Topte/.venv/bin/python" ]; then
    echo "The converters are in $ADDON_DIR, without the Python environments initModOptim converts with (about 1.3 GB). To make them: $0 --envs" >&2
else
    echo "The converters are in $ADDON_DIR." >&2
fi
