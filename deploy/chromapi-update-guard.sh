#!/bin/sh
# Chromapi, ExecStartPre of chromapid@ and chromapi@: back to the previous version if an update does not run.
# 2 units per boot: 6 starts is about 3 boots. Installed as /usr/local/sbin/chromapi-update-guard by install_system.sh.
TRIES=6
f="${XDG_CONFIG_HOME:-$HOME/.config}/chromapi/update-pending"
[ -f "$f" ] || exit 0
read -r previous repo python tries < "$f" || { rm -f "$f"; exit 0; }
if [ "${tries:-0}" -lt "$TRIES" ]; then
    echo "$previous $repo $python $((${tries:-0} + 1))" > "$f"
    exit 0
fi
echo "chromapi-update-guard: the new version did not run, back to $previous"
git -C "$repo" checkout --quiet --detach "$previous" && "$python" -m pip install --quiet -e "$repo[audio,rl]"
rm -f "$f"
