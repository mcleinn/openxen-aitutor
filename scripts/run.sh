#!/bin/bash
# Start the tutor orchestrator (speech recognition runs in-process; TTS and avatar workers are spawned on demand).
# Optional settings go into /opt/tutor/local.env (not in git), e.g. TUTOR_PORT, TUTOR_MCP_SERVERS, TUTOR_PARAKEET.
set -e
ROOT=/opt/tutor          # the workers expect this location, see README "Install"
[ -f "$ROOT/local.env" ] && { set -a; . "$ROOT/local.env"; set +a; }
cd "$ROOT/app"
export TUTOR_ROOT=$ROOT
export NEMO_CACHE_DIR=$ROOT/models/cache/nemo NUMBA_CACHE_DIR=$ROOT/models/cache/numba
export MPLCONFIGDIR=$ROOT/models/cache/matplotlib XDG_CACHE_HOME=$ROOT/models/cache
export HF_HOME=$ROOT/models HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$ROOT/bin:$PATH"     # claude CLI, uv, ffmpeg
mkdir -p "$NEMO_CACHE_DIR" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR" "$ROOT/run" "$ROOT/logs"
[ -x .venv/bin/uvicorn ] || { echo "app/.venv is missing: run scripts/install.sh first" >&2; exit 1; }
exec .venv/bin/uvicorn server:app --host 127.0.0.1 --port "${TUTOR_PORT:-8792}" --workers 1 --log-level warning
