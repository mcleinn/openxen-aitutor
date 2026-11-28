#!/bin/bash
# Install everything the tutor needs below /opt/tutor: tools, third-party code, Python environments, models.
#
#   scripts/install.sh            everything except AVTR-1
#   scripts/install.sh avtr1      also the AVTR-1 avatar (gated weights: needs a Hugging Face login, see README)
#
# Safe to run again: finished steps are skipped. Needs no root. Downloads about 35 GB (50 GB with AVTR-1).
set -euo pipefail
ROOT=/opt/tutor
WANT_AVTR1=0; [ "${1:-}" = avtr1 ] && WANT_AVTR1=1
say() { printf '\n== %s\n' "$*"; }
die() { echo "install: $*" >&2; exit 1; }

[ "$(cd "$(dirname "$0")/.." && pwd -P)" = "$ROOT" ] || die "the repository must be at $ROOT (the workers use this path)"
cd "$ROOT"
command -v python3.12 >/dev/null || die "python3.12 not found"
python3.12 -c 'import venv, ensurepip' 2>/dev/null || die "python3.12 lacks venv (Debian/Ubuntu: apt install python3.12-venv)"
for c in git curl tar; do command -v $c >/dev/null || die "$c not found"; done
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (an NVIDIA GPU with a current driver is required)"
command -v claude >/dev/null || [ -x "$HOME/.local/bin/claude" ] || \
    echo "note: the claude CLI was not found; install Claude Code and log in before starting the tutor"

export HF_HOME=$ROOT/models HF_HUB_DISABLE_XET=1 TORCH_HOME=$ROOT/models/torch
export UV_CACHE_DIR=$ROOT/.tools/uv-cache UV_HTTP_TIMEOUT=300
mkdir -p bin models third_party run logs

say "tools: uv and ffmpeg (into .tools/, linked from bin/)"
if [ ! -x bin/uv ] || [ ! -x bin/ffmpeg ]; then
    python3.12 -m venv .tools
    .tools/bin/pip -q install uv imageio-ffmpeg
    ln -sf "$ROOT/.tools/bin/uv" bin/uv
    ln -sf "$(.tools/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" bin/ffmpeg
fi
UV=$ROOT/bin/uv

clone() {   # clone <url> <dir> <commit>
    if [ ! -d "third_party/$2/.git" ]; then
        git clone -q "$1" "third_party/$2"
        git -C "third_party/$2" -c advice.detachedHead=false checkout -q "$3"
    fi
}
sync() {    # sync <folder>: build its .venv from pyproject.toml + uv.lock
    say "environment: $1"
    (cd "$1" && "$UV" sync --locked --python 3.12)
}

say "third-party code"
clone https://github.com/Soul-AILab/SoulX-FlashHead SoulX-FlashHead 9bc03de06bb0de82cd6bc477804512ae06144bf2

sync app
sync workers/tts_qwen
sync workers/avatar_flashhead
sync workers/landmarks

HF=$ROOT/workers/avatar_flashhead/.venv/bin/huggingface-cli
say "models: speech recognition (Parakeet v3, 2.5 GB)"
"$HF" download nvidia/parakeet-tdt-0.6b-v3 parakeet-tdt-0.6b-v3.nemo >/dev/null
say "models: voice (Qwen3-TTS 1.7B Base, 4.5 GB)"
"$HF" download Qwen/Qwen3-TTS-12Hz-1.7B-Base >/dev/null
say "models: FlashHead Lite (7.5 GB) and wav2vec2"
"$HF" download Soul-AILab/SoulX-FlashHead-1_3B --include "config.json" "model_index.json" "Model_Lite/*" "VAE_LTX/*" \
    --local-dir models/SoulX-FlashHead-1_3B >/dev/null
"$HF" download facebook/wav2vec2-base-960h --include "*.json" "model.safetensors" \
    --local-dir models/wav2vec2-base-960h >/dev/null
say "models: face landmarks"
workers/landmarks/.venv/bin/python -c "
import face_alignment
face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device='cpu', flip_input=False)"

if [ $WANT_AVTR1 = 1 ]; then
    say "AVTR-1: third-party code and the CUDA compiler (for one TensorRT plugin)"
    clone https://github.com/avaturn-live/avtr-1 avtr-1 eb1e5a89ed7bec3debe712b090efd676b3a420bd
    clone https://github.com/SeanWangJS/grid-sample3d-trt-plugin grid-sample3d-trt-plugin f964750b8ce8d5453251a4036572d471a4c395e1
    if [ ! -d third_party/TensorRT-10.16/include ]; then
        git clone -q --depth 1 --branch v10.16 --filter=blob:none --sparse https://github.com/NVIDIA/TensorRT third_party/TensorRT-10.16
        git -C third_party/TensorRT-10.16 sparse-checkout set include
    fi
    D=$ROOT/.tools/cuda-12.8-redist
    if [ ! -x "$D/bin/nvcc" ]; then
        command -v g++ >/dev/null || die "g++ not found (needed to build the AVTR-1 plugin)"
        mkdir -p "$D/dl"
        B=https://developer.download.nvidia.com/compute/cuda/redist
        for p in \
            "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3" \
            "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68" \
            "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"; do
            set -- $p; f=$D/dl/$(basename "$1")
            curl -sSfLo "$f" "$B/$1"
            echo "$2  $f" | sha256sum -c - >/dev/null
            tar -xJf "$f" -C "$D" --strip-components=1
        done
        rm -rf "$D/dl"
    fi
    sync workers/avatar_avtr1
    say "AVTR-1: download weights and build the TensorRT engines (about 20 minutes)"
    if ! (cd workers/avatar_avtr1 && .venv/bin/python worker.py --setup); then
        echo "AVTR-1 setup did not finish. Accept the licence at https://huggingface.co/avaturn-live/avtr-1, then"
        echo "  HF_HOME=$ROOT/models workers/avatar_avtr1/.venv/bin/hf auth login"
        echo "and run this script again with 'avtr1'. The rest of the tutor works without it."
    fi
fi

say "done"
cat <<EOF
Try it:        scripts/run.sh          (then open http://127.0.0.1:8792/ on this machine)
As a service:  sed "s/YOUR_USER/\$USER/" deploy/tutor.service | sudo tee /etc/systemd/system/tutor.service
               sudo systemctl daemon-reload && sudo systemctl enable --now tutor
A browser on another device needs https for the microphone; see README "Reach it from other devices".
EOF
