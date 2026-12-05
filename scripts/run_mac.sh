#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

python_bin=${DECKHAND_PYTHON:-python3}
venv="$PWD/.deckhand/mac-venv"
port=${DECKHAND_PORT:-8765}
export DECKHAND_DATA="${DECKHAND_DATA:-$PWD/.deckhand/mac}"
export DECKHAND_MODELS="${DECKHAND_MODELS:-$PWD/.deckhand/models}"
export DECKHAND_DEFAULT_RECOGNITION_MODE=manual
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

for utility in ffmpeg ffprobe; do
  if ! command -v "$utility" >/dev/null; then
    printf 'Deckhand needs %s. Install FFmpeg with Homebrew and try again.\n' "$utility" >&2
    exit 1
  fi
done
if [[ ! -x "$venv/bin/python" ]]; then
  "$python_bin" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Select Python 3.10–3.12 with DECKHAND_PYTHON"'
  "$python_bin" -m venv "$venv"
fi
if ! cmp -s requirements.txt "$venv/deckhand-requirements.txt"; then
  "$venv/bin/python" -m pip install --disable-pip-version-check -r requirements.txt
  cp requirements.txt "$venv/deckhand-requirements.txt"
fi
"$venv/bin/python" scripts/fetch_models.py "$DECKHAND_MODELS"
printf 'Deckhand booth http://127.0.0.1:%s/\n' "$port"
exec "$venv/bin/python" -m uvicorn deckhand.server:app --host 127.0.0.1 --port "$port" --no-access-log
