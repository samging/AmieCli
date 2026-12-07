#!/usr/bin/env bash
#set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -x "$SCRIPT_DIR/bin/amie" ]]; then
    AMIE_ROOT="$SCRIPT_DIR"
else
    AMIE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
fi

ADDON_BASE="${XDG_DATA_HOME:-$HOME/.local/share}/amie/addOn"
ADDON_DIR="$ADDON_BASE/amieConvertor"
CONVERTORS_URL="https://github.com/samging/AmieConversion.git"

post_call() {
  cd $ADDON_DIR
  git submodule update --init --recursive
}

run() {
    if ! command -v git >/dev/null 2>&1; then
        echo "git is not installed" >&2
        exit 1
    fi
    echo "git found at: $(command -v git)"
    mkdir -p "$ADDON_BASE"
    git_ver=$(git --version 2>/dev/null | grep -oE "[0-9]{1,3}\.[0-9]{1,3}")
    IFS="." read -r majorGhv minorGhv _ <<< "$git_ver"

    echo "HERE: $majorGhv | $minorGhv | $git_ver  "

    ver_num=$(( 10#${majorGhv:-0} * 100 + 10#${minorGhv:-0} ))

    if [[ -d "$ADDON_DIR/.git" ]]; then
        case "$ver_num" in #checks if git_ver was computed
          $(( ver_num >= 213 )) ) git -C "$ADDON_DIR" pull --ff-only ;;
          $(( ver_num <  212 )) ) (cd "$ADDON_DIR" && git pull) ;;
        esac
    else
        case $(( ver_num > 0 ? 1 : 0 ))  in
          0) echo "[ERROR]: No git --version found" >&2 \ return 1 ;;
          $(( ver_num >= 213  )) ) git clone --recurse-submodules -j8 "$CONVERTORS_URL" && post_call ;;
          $(( ver_num <  212 )) ) git clone --recursive -j8 "$CONVERTORS_URL" && post_call ;;
          $(( ver_num > 165 )) ) git clone --recursive "$CONVERTORS_URL" && post_call ;;
          $(( ver_num < 165)) ) git clone "$CONVERTORS_URL" && post_call ;;
        esac
    fi
}

run
