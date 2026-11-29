#!/bin/sh
# Chromapi, as root after `chromapi update`: install_system.sh of the signed release the SDK is on.
# The clone is the user's: tag checked with root's keys, files read from its objects, nothing of the clone runs.
# Installed as /usr/local/sbin/chromapi-system by deploy/install_system.sh.
set -eu
CONF="${1:-/etc/chromapi/system.conf}"  # REPO, ROBOT_USER, VENV, SIGNERS, STATE, PENDING (root's: install_system.sh)
. "$CONF"
# Only right after `chromapi update` (its update-pending, a trigger only): never an older release's files
if [ -n "${PENDING:-}" ] && [ ! -f "$PENDING" ]; then
    echo "chromapi-system: no update just installed, nothing to do"
    exit 0
fi
export GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0

g() {
    git -C "$REPO" -c safe.directory="$REPO" -c core.fsmonitor=false -c gpg.program=false \
        -c gpg.openpgp.program=false -c gpg.x509.program=false -c gpg.ssh.program=ssh-keygen \
        -c gpg.ssh.allowedSignersFile="$SIGNERS" "$@"
}

tag="$(g describe --tags --exact-match HEAD 2>/dev/null)" || { echo "chromapi-system: not on a release, nothing to install"; exit 0; }
obj="$(g rev-parse --verify --quiet "refs/tags/$tag")"  # this object only, from here on: a ref may move, it cannot
if ! g verify-tag "$obj" >/dev/null 2>&1; then
    echo "chromapi-system: $tag is not signed by an allowed key, nothing installed" >&2
    exit 1
fi
if [ "$(cat "$STATE" 2>/dev/null || true)" = "$obj" ]; then
    echo "chromapi-system: the system files of $tag are installed already"
    exit 0
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
g ls-tree -r --name-only "$obj" -- deploy/ | while IFS= read -r file; do
    mkdir -p "$tmp/$(dirname "$file")"
    g cat-file blob "$obj:$file" > "$tmp/$file"
done
bash "$tmp/deploy/install_system.sh" "$ROBOT_USER" "$VENV" "$REPO" "$tmp/deploy"
mkdir -p "$(dirname "$STATE")"
echo "$obj" > "$STATE"
echo "chromapi-system: the system files of $tag are installed (applied at the next boot)"
