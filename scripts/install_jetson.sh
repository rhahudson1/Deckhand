#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")/.."
app_dir=$(pwd -P)
data_dir=${DECKHAND_DATA:-"$HOME/.local/share/deckhand"}
python_bin=${DECKHAND_PYTHON:-python3}
port=${DECKHAND_PORT:-8765}
"$python_bin" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,12), "Select Python 3.10–3.12 with DECKHAND_PYTHON"'
tools_root="$HOME/.local/share/deckhand-tools"
wheelhouse=${DECKHAND_WHEELS:-"$HOME/.cache/deckhand/wheels"}
if [[ -x "$tools_root/root/usr/bin/ffmpeg" ]]; then
  mkdir -p "$tools_root/bin"
  for utility in ffmpeg ffprobe; do
    cat > "$tools_root/bin/$utility" <<WRAPPER
#!/bin/sh
export LD_LIBRARY_PATH="$tools_root/root/usr/lib/aarch64-linux-gnu\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$tools_root/root/usr/bin/$utility" "\$@"
WRAPPER
    chmod 755 "$tools_root/bin/$utility"
  done
  export PATH="$tools_root/bin:$PATH"
fi
for utility in ffmpeg ffprobe arecord; do
  if ! command -v "$utility" >/dev/null; then
    echo "Missing $utility. Install the Ubuntu packages ffmpeg and alsa-utils." >&2
    exit 1
  fi
done
if [ ! -x .venv/bin/python ]; then
  if "$python_bin" -c 'import ensurepip' 2>/dev/null; then
    "$python_bin" -m venv .venv
  else
    "$python_bin" -m venv --without-pip .venv
  fi
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  pip_wheel=$(find "$wheelhouse" -maxdepth 1 -name 'pip-*.whl' -print -quit)
  test -f "$pip_wheel" || { echo "Install python3-venv or stage a pip wheel in $wheelhouse." >&2; exit 1; }
  PYTHONPATH="$pip_wheel" .venv/bin/python -m pip install --no-index --ignore-installed "$pip_wheel"
fi
if [[ -d "$wheelhouse" ]]; then
  .venv/bin/python -m pip install --disable-pip-version-check --find-links "$wheelhouse" --no-index -r requirements.txt ||
    .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
else
  .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
fi
.venv/bin/python scripts/fetch_models.py "$data_dir/models"
.venv/bin/python -c 'from pathlib import Path; from deckhand.music import MusicAnalyzer; import sys; m=MusicAnalyzer(Path(sys.argv[1])); print(m.model_status); sys.exit(m.base is None)' "$data_dir/models"
mkdir -p "$HOME/.config/systemd/user" "$data_dir"
trt_engine=${DECKHAND_TRT_ENGINE:-"$data_dir/models/discogs-effnet-fp32.plan"}
if [[ -s "$trt_engine" ]]; then
  trt_path=$("$python_bin" -c 'import importlib.util,pathlib; spec=importlib.util.find_spec("tensorrt"); print(pathlib.Path(spec.origin).parent if spec and spec.origin else "")')
  venv_site=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  if [[ -d "$trt_path" && ! -e "$venv_site/tensorrt" ]]; then
    ln -s "$trt_path" "$venv_site/tensorrt"
  fi
else
  trt_engine=""
fi
umask 077
unit="$HOME/.config/systemd/user/deckhand.service"
cat > "$unit" <<UNIT
[Unit]
Description=Deckhand DJ monitor

[Service]
Type=simple
WorkingDirectory=$app_dir
Environment="DECKHAND_DATA=$data_dir"
Environment="DECKHAND_TRT_ENGINE=$trt_engine"
Environment="PATH=$tools_root/bin:/usr/local/bin:/usr/bin:/bin"
Environment="DECKHAND_DEVICE=${DECKHAND_DEVICE:-auto}"
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=2
ExecStart="$app_dir/.venv/bin/python" -m uvicorn deckhand.server:app --host 0.0.0.0 --port $port --no-access-log
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
UNIT
systemd-analyze --user verify "$unit"
systemctl --user daemon-reload
systemctl --user enable deckhand.service
systemctl --user restart deckhand.service
for attempt in $(seq 1 35); do
  if .venv/bin/python -c 'import json,sys,urllib.request; print(json.load(urllib.request.urlopen("http://127.0.0.1:"+sys.argv[1]+"/api/health",timeout=2)))' "$port" 2>/dev/null; then
    printf 'Dashboard port %s on Jetson address(es): ' "$port"
    hostname -I
    exit 0
  fi
  sleep 1
done
journalctl --user -u deckhand.service -n 30 --no-pager
exit 1
