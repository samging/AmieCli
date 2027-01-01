#!/bin/sh
# Installs the vektor interpreter so that vektor runs from any shell, on a Mac or on Linux: the built distribution goes
# to PREFIX/lib/vektor and PREFIX/bin/vektor links to its bin/vektor. PREFIX is ~/.local unless --prefix says otherwise;
# /usr/local needs sudo, so build as yourself first and then: sudo vektor/install.sh --prefix /usr/local --no-build
#
#   install.sh [--prefix DIR] [--envs] [--no-build] [--no-jdk] [--uninstall]
#   curl -sSf https://raw.githubusercontent.com/samging/AmieCli/main/vektor/install.sh | bash -s -- [options]
#
# Not run from a checkout, as in the second line, it first clones AmieCli (VEKTOR_BRANCH, else main) into
# ${XDG_DATA_HOME:-~/.local/share}/vektor/source, or brings that clone up to date, and goes on from there.
#
# vektor runs on a JDK 25. Without one, install.sh gets one first: Homebrew's openjdk@25 on a Mac, the openjdk-25
# package on Debian and Ubuntu (apt, with sudo), and where neither can, Eclipse Temurin's JDK unpacked under
# PREFIX/lib/jdk-25, which needs no root. --no-jdk skips that and stops instead.
# --envs also installs the converters initModelOptimized uses, each by the script its installer.txt names, side by side (about
# 1.3 GB of Python packages, 1.9 GB on a Mac with CoreML's, with uv); without it they are only fetched.
# --no-build installs what ./gradlew :vektor:installDist built last; --uninstall removes the install (not the JDK).
set -e
here=$(cd "$(dirname "$0")" && pwd)
# Through curl | bash there is no file to stand beside: $0 is the shell
checkout=no
[ -f "$0" ] && [ -f "$here/jdk.sh" ] && [ -f "$here/../gradlew" ] && checkout=yes
prefix="$HOME/.local"
data="${XDG_DATA_HOME:-$HOME/.local/share}/vektor"
envs=no
build=yes
jdk=yes
uninstall=no
while [ $# -gt 0 ]; do
    case "$1" in
        --prefix) prefix="$2"; shift ;;
        --prefix=*) prefix="${1#--prefix=}" ;;
        --no-build) build=no ;;
        --no-jdk) jdk=no ;;
        --envs) envs=yes ;;
        --uninstall) uninstall=yes ;;
        -h|--help)
            if [ -f "$0" ]; then sed -n '2,/^set -e/p' "$0" | sed -e '/^set -e/d' -e 's/^# \{0,1\}//'
            else echo "install.sh [--prefix DIR] [--envs] [--no-build] [--no-jdk] [--uninstall]"; fi
            exit 0 ;;
        *) echo "install.sh: unknown option $1" >&2; echo "Try install.sh --help." >&2; exit 2 ;;
    esac
    shift
done
home="$prefix/lib/vektor"
link="$prefix/bin/vektor"
# The install and the command of an earlier version, by the name it had: this one takes their place
former="$prefix/lib/amie"
formerLink="$prefix/bin/amie"
# An install of vektor has its own jar in lib/cli
installed() { [ -f "$home/lib/cli/vektor.jar" ]; }
formerInstalled() { [ -f "$former/lib/cli/amie.jar" ] || [ -f "$former/lib/amie.jar" ]; }
removeFormer() {
    case "$(readlink "$formerLink" 2>/dev/null)" in ../lib/amie/*) rm "$formerLink" ;; esac
    if formerInstalled; then rm -r "$former"; fi
}

if [ "$uninstall" = yes ]; then
    case "$(readlink "$link" 2>/dev/null)" in ../lib/vektor/* | ../lib/amie/*) rm "$link" ;; esac
    removeFormer
    if installed; then rm -r "$home"; fi
    echo "vektor is no longer installed under $prefix."
    exit 0
fi

# Another program of that name is left alone
if [ -e "$link" ] || [ -L "$link" ]; then
    case "$(readlink "$link")" in
        ../lib/vektor/* | ../lib/amie/*) ;;
        *) echo "install.sh: $link exists and isn't this vektor; choose another --prefix or move it away." >&2; exit 1 ;;
    esac
fi

if [ "$checkout" = no ]; then
    command -v git >/dev/null || { echo "install.sh: git is needed to fetch vektor's source; install it first." >&2; exit 1; }
    source="$data/source"
    branch="${VEKTOR_BRANCH:-main}"
    if [ -d "$source/.git" ]; then
        echo "Updating vektor's source in $source..." >&2
        # Refused when files there were changed by hand, which are then left as they are
        git -C "$source" fetch --quiet --depth 1 origin "$branch" && git -C "$source" checkout --quiet --detach FETCH_HEAD ||
            { echo "install.sh: $source couldn't be brought to $branch; see above, or move it away and run this again." >&2; exit 1; }
    elif [ -e "$source" ]; then
        echo "install.sh: $source exists and isn't a clone of vektor; move it away and run this again." >&2
        exit 1
    else
        echo "Fetching vektor's source into $source..." >&2
        mkdir -p "$data"
        git clone --quiet --depth 1 --branch "$branch" "${VEKTOR_SOURCE_URL:-https://github.com/samging/AmieCli.git}" "$source"
    fi
    set -- --prefix "$prefix"
    [ "$build" = no ] && set -- "$@" --no-build
    [ "$jdk" = no ] && set -- "$@" --no-jdk
    [ "$envs" = yes ] && set -- "$@" --envs
    # Standard input is the rest of this script: not for what runs next
    exec sh "$source/vektor/install.sh" "$@" </dev/null
fi

# A JDK 25, found by jdk.sh (sourced in a subshell first, since it exits when there is none) or installed now
has_jdk() { (. "$here/jdk.sh") >/dev/null 2>&1; }

# The converters (AmieConversion) into the add-on folder: a process of its own, whose failure is a warning, since
# vektor runs without them
addOn() {
    script="$here/sharedLibrariesImport.sh"
    if [ ! -r "$script" ]; then
        echo "install.sh: $script is missing, so the converters weren't fetched." >&2
        return 0
    fi
    if [ "$envs" = yes ]; then set -- --envs; else set --; fi
    bash "$script" "$@" && return 0
    echo "install.sh: vektor is installed; the converters aren't complete (above), so initModelOptimized runs models on ONNX Runtime until they are." >&2
    # A warning, unless they were asked for
    [ "$envs" = no ]
}

# modelrt, the Kotlin library of AmieConversion that vektor is built with, is in no public repository: where the local Maven one
# doesn't have the version vektor names, it is built from the converters' source at the commit this source goes with.
# Built so it has no ExecuTorch in it, which AmieConversion's runtime/build.sh makes from C++
modelrt() {
    version=$(sed -n 's/.*"modelrt:modelrt:\([0-9][0-9.]*\)".*/\1/p' "$here/../runtime/build.gradle.kts" | head -1)
    [ -z "$version" ] || [ -f "$HOME/.m2/repository/modelrt/modelrt/$version/modelrt-$version.jar" ] && return 0
    addon="$data/addOn/converters"
    # As sharedLibrariesImport.sh does: those of an earlier version stay where they are
    earlier="$(dirname "$data")/amie/addOn/amieConvertor"
    if [ ! -e "$addon" ] && [ -d "$earlier/.git" ]; then addon="$earlier"; fi
    [ -d "$addon/.git" ] || bash "$here/sharedLibrariesImport.sh" || return 1
    echo "Building modelrt $version, which vektor is built with..." >&2
    commit=$(tr -d '[:space:]' < "$here/AmieConversion.commit")
    # Converters installed for an earlier vektor don't have the commit yet
    git -C "$addon" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$addon" fetch -q --depth 1 origin "$commit" 2>/dev/null || commit=HEAD
    made=$(mktemp -d)
    # shellcheck disable=SC2046
    git -C "$addon" archive "$commit" kotlin $(git -C "$addon" ls-tree --name-only "$commit" LICENSE NOTICE) | tar -x -C "$made"
    if [ -d "$addon/runtime/dist" ]; then mkdir "$made/runtime" && cp -R "$addon/runtime/dist" "$made/runtime/dist"
    else echo "install.sh: $addon/runtime/dist isn't built, so models run on ONNX Runtime only; runtime/build.sh there builds it, then delete ~/.m2/repository/modelrt and run this again." >&2; fi
    status=0
    (cd "$made/kotlin" && ./gradlew -q publishToMavenLocal) || status=1
    rm -rf "$made"
    return $status
}
# Temurin's JDK 25 for this machine, unpacked under PREFIX/lib/jdk-25: no root needed, and jdk.sh looks there
temurin() {
    machine=$(uname -m)
    # A shell under Rosetta says x86_64 on an Apple silicon Mac
    [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] && machine=arm64
    case "$machine" in
        arm64|aarch64) arch=aarch64 ;;
        x86_64|amd64) arch=x64 ;;
        *) echo "install.sh: no Temurin JDK for $machine; install a JDK 25 yourself and set VEKTOR_JAVA_HOME." >&2; return 1 ;;
    esac
    case "$(uname -s)" in
        Darwin) os=mac ;;
        Linux) os=linux ;;
        *) echo "install.sh: no Temurin JDK for $(uname -s); install a JDK 25 yourself and set VEKTOR_JAVA_HOME." >&2; return 1 ;;
    esac
    command -v curl >/dev/null || { echo "install.sh: curl is needed to download a JDK; install it, or a JDK 25, first." >&2; return 1; }
    url="https://api.adoptium.net/v3/binary/latest/25/ga/$os/$arch/jdk/hotspot/normal/eclipse"
    echo "Downloading Eclipse Temurin JDK 25 for $os $arch into $prefix/lib/jdk-25..." >&2
    rm -rf "$prefix/lib/jdk-25.part"
    mkdir -p "$prefix/lib/jdk-25.part"
    curl -fsSL "$url" | tar -xz -C "$prefix/lib/jdk-25.part"
    rm -rf "$prefix/lib/jdk-25"
    mv "$prefix/lib/jdk-25.part"/jdk-25* "$prefix/lib/jdk-25"
    rm -rf "$prefix/lib/jdk-25.part"
}

install_jdk() {
    echo "vektor needs a JDK 25 and none was found." >&2
    case "$(uname -s)" in
        Darwin)
            if command -v brew >/dev/null; then
                echo "Installing Homebrew's openjdk@25..." >&2
                brew install openjdk@25
            else
                temurin
            fi ;;
        Linux)
            if command -v apt-get >/dev/null && apt-cache show openjdk-25-jdk-headless >/dev/null 2>&1; then
                echo "Installing openjdk-25-jdk-headless with apt..." >&2
                if [ "$(id -u)" = 0 ]; then apt-get install -y openjdk-25-jdk-headless
                else sudo apt-get install -y openjdk-25-jdk-headless; fi
            else
                temurin
            fi ;;
        *) temurin ;;
    esac
}

if ! has_jdk; then
    if [ "$jdk" = no ]; then
        echo "install.sh: vektor needs a JDK 25 and found none; without --no-jdk it would install one." >&2
        exit 2
    fi
    mkdir -p "$prefix/lib"
    install_jdk
    if ! has_jdk; then
        echo "install.sh: a JDK 25 was installed but jdk.sh still finds none; set VEKTOR_JAVA_HOME to its folder and run again." >&2
        exit 2
    fi
fi
. "$here/jdk.sh"
built="$here/build/install/vektor"
if [ "$build" = yes ]; then
    modelrt || { echo "install.sh: modelrt couldn't be built (above), and vektor can't be without it." >&2; exit 1; }
    echo "Building vektor..." >&2
    (cd "$here/.." && ./gradlew -q :vektor:installDist)
elif [ ! -x "$built/bin/vektor" ]; then
    echo "install.sh: nothing is built yet, so --no-build has nothing to install: run it without." >&2
    exit 1
fi

mkdir -p "$prefix/lib" "$prefix/bin"
# Only what an earlier install left is replaced; another lib/vektor is left alone
if [ -e "$home" ] && ! installed; then
    echo "install.sh: $home exists and isn't a vektor install; choose another --prefix or move it away." >&2
    exit 1
fi
rm -rf "$home"
cp -R "$built" "$home"
ln -sf "../lib/vektor/bin/vektor" "$link"
removeFormer

echo "Installed $("$link" --version | head -1) at $link"
# A session still open reads the jars again by their path, so its next line fails until vektor is started again
if pgrep -f "$home/lib/(cli/)?vektor.jar" >/dev/null 2>&1; then
    echo "A vektor session is still open: leave it with :quit and start vektor again, it can't read the new version's classes."
fi
case ":$PATH:" in
    *":$prefix/bin:"*) ;;
    *) echo "$prefix/bin isn't on your PATH yet: add it, in ~/.zshrc or ~/.bashrc, with" ; echo "  export PATH=\"$prefix/bin:\$PATH\"" ;;
esac

addOn
