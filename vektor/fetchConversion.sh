#!/usr/bin/env bash
# Fetches AmieConversion (https://github.com/samging/AmieConversion, branch CoreML), a repository of its own, into DIR at the commit
# this source goes with, which AmieConversion.commit names (in full: GitHub gives none by a short one); and the submodules of it that are asked for, none without.
# For the build machines: on your own, clone it beside AmieCli, ~/GitHubRepository/AmieConversion.
#
# Usage: fetchConversion.sh DIR [SUBMODULE...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ $# -ge 1 ] || { echo "usage: fetchConversion.sh DIR [SUBMODULE...]" >&2; exit 2; }
dir="$1"
shift
[ ! -e "$dir" ] || { echo "fetchConversion.sh: $dir exists already" >&2; exit 1; }
commit="$(tr -d '[:space:]' < "$here/AmieConversion.commit")"
git init -q "$dir"
git -C "$dir" fetch -q --depth 1 "${VEKTOR_CONVERTORS_URL:-https://github.com/samging/AmieConversion.git}" "$commit"
git -C "$dir" checkout -q --detach FETCH_HEAD
[ $# -eq 0 ] || git -C "$dir" submodule --quiet update --init --depth 1 "$@"
echo "AmieConversion $commit is in $dir"
