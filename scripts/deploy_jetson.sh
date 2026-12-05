#!/usr/bin/env bash
set -euo pipefail
target=${1:?Usage: deploy_jetson.sh user@jetson}
case "$target" in -*) echo 'Invalid SSH destination.' >&2; exit 2;; esac
cd -- "$(dirname -- "$0")/.."
options=(-o StrictHostKeyChecking=yes -o ConnectTimeout=10)
if [[ -n ${DECKHAND_SSH_SOCKET:-} ]]; then
    options+=(-S "$DECKHAND_SSH_SOCKET" -o BatchMode=yes)
fi
release="deckhand-$(date -u +%Y%m%dT%H%M%SZ)-$$"
location=".local/share/deckhand-releases/$release"
ssh "${options[@]}" "$target" "mkdir -p '$location'"
COPYFILE_DISABLE=1 tar --exclude '__pycache__' -czf - deckhand scripts requirements.txt README.md |
    ssh "${options[@]}" "$target" "tar -xzf - -C '$location'"
ssh "${options[@]}" "$target" "cd '$location' && bash scripts/install_jetson.sh"
