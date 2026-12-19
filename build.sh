#!/usr/bin/env bash
set -uo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DOCKER=${DOCKER:-sudo docker}
SRC="$ROOT/src"
LOG="$ROOT/build.log"

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [vX.Y.Z]" >&2
    exit 2
fi
if [[ $# -eq 1 ]]; then
    VERSION=$1
else
    VERSION=$(curl -fsSL https://api.github.com/repos/immich-app/immich/releases/latest \
        | python3 -c 'import json, sys; release = json.load(sys.stdin); assert not release["prerelease"]; print(release["tag_name"])') || exit 1
fi
case "$VERSION" in
    v[0-9]*) ;;
    *) echo "Invalid Immich tag: $VERSION" >&2; exit 2 ;;
esac
echo "Requested Immich version: $VERSION"

if ! $DOCKER version >/dev/null 2>&1; then
    echo "Docker is not accessible. Set DOCKER or fix socket permissions." >&2
    exit 1
fi

if [[ -d "$SRC/.git" ]] && [[ $(git -C "$SRC" describe --tags --exact-match 2>/dev/null) != "$VERSION" ]]; then
    echo "$SRC belongs to another Immich tag; move it aside before rebuilding." >&2
    exit 1
fi
if [[ ! -d "$SRC/.git" ]]; then
    if [[ -e "$SRC" ]]; then
        echo "$SRC exists but is not an Immich Git checkout." >&2
        exit 1
    fi
    git clone --depth 1 --branch "$VERSION" https://github.com/immich-app/immich.git "$SRC" || exit 1
fi
if [[ -n $(git -C "$SRC" status --porcelain) ]]; then
    echo "$SRC has local changes; refusing to build them." >&2
    exit 1
fi

COMMIT=$(git -C "$SRC" rev-parse HEAD) || exit 1
mkdir -p "$ROOT/cache"
echo "Building Immich $VERSION ($COMMIT) for linux/arm64" | tee "$LOG"

$DOCKER build \
    --platform linux/arm64 \
    --progress=plain \
    --build-arg "IMMICH_VERSION=$VERSION" \
    --build-arg "IMMICH_SOURCE_COMMIT=$COMMIT" \
    -f "$ROOT/Dockerfile" \
    -t "immich-ml-spark:$VERSION" \
    -t immich-ml-spark:latest \
    "$ROOT" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}
if [[ $status -ne 0 ]]; then
    echo "Build failed with status $status; see $LOG" >&2
    exit "$status"
fi

$DOCKER image inspect "immich-ml-spark:$VERSION" --format 'Built {{.Id}} for {{.Os}}/{{.Architecture}}'
