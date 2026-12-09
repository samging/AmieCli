#!/usr/bin/env bash

set -euo pipefail

# read requirement file and install with installer by default with <whatever> when asked to.

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$BASE/setupModules.sh"
source "$BASE/config.sh"

parseSetupScript() {
  local input="$1"
  local file_path="$input"

  # Only prepend $PWD when given a relative path
  if [[ "$file_path" != /* ]]; then
    file_path="$PWD/$file_path"
  fi

  if [[ ! -f "$file_path" ]]; then
    echo "Error: requirement file not found: $file_path" >&2
    return 1
  fi

  local dependencies=()
  IFS=$'\n' read -r -d '' -a dependencies < "$file_path" || true

  # Guard empty array expansion for macOS Bash 3.2 with set -u
  if (( ${#dependencies[@]} == 0 )); then
    return 0
  fi

  local regex='^(\([a-zA-Z_-]+\)|installer|hardLinked|script)?[[:space:]]*<?([a-zA-Z0-9._-]+)>?(===?)?([0-9a-zA-Z._-]+)?$'

  for dep in "${dependencies[@]}"; do
    [[ -z "$dep" ]] && continue
    if [[ "$dep" =~ $regex ]]; then
      local specifier="${BASH_REMATCH[1]:-}"
      specifier="${specifier#(}"
      specifier="${specifier%)}"

      local package="${BASH_REMATCH[2]:-}"
      package="${package#<}"
      package="${package%>}"

      local version="${BASH_REMATCH[4]:-}"
      echo "$package <<<< "
      case "$specifier" in
        installer)
          echo "Installing with installer: "
          handlePlatformInstall "$package - $version"
          ;;
        hardLinked)
          echo "Installing with hardLinked: "
          handleHardLinkedInstall "$package"
          ;;
        script)
          echo "Installing with script: "
          bash "$SHELL_PATH/$package"
          ;;
        *)
          echo "NOT FOUND!!"
          ;;
      esac

      echo "$specifier $package $version"
    fi
  done
}

parseSetupScript "${1:?Usage: $0 <requirement-file>}"
