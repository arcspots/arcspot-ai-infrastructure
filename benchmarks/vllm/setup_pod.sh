#!/usr/bin/env bash
# Prepares a rented RunPod machine: safety timer, checks, vLLM and the model.
# Usage: bash benchmarks/vllm/setup_pod.sh [minutes until the Pod stops itself, default 90]
set -euo pipefail

MINUTES="${1:-90}"
VLLM_VERSION="0.35.0"
MODEL="Qwen/Qwen2.5-7B-Instruct"
REVISION="a09a35458c702b33eeacc393d103063234e8bc28"
VENV="/root/vllm"
export HF_HOME="/workspace/hf"

fail() { echo "ERROR: $*" >&2; exit 1; }

[[ "$MINUTES" =~ ^[1-9][0-9]*$ ]] || fail "the time limit must be a whole number of minutes"

# The timer comes first, so that it also covers a setup that hangs or fails.
if [[ -n "${RUNPOD_POD_ID:-}" ]] && runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1; then
    # A second run of this script replaces the first timer.
    [[ -f /tmp/stop-timer.pid ]] && kill -- "-$(cat /tmp/stop-timer.pid)" 2>/dev/null || true
    setsid nohup bash -c "sleep ${MINUTES}m; runpodctl pod stop '$RUNPOD_POD_ID'" \
        >/tmp/stop-timer.log 2>&1 &
    echo $! >/tmp/stop-timer.pid
    echo "Safety timer: this Pod stops itself in $MINUTES minutes."
else
    echo "WARNING: NO SAFETY TIMER. This Pod will not stop by itself."
    echo "WARNING: set an alarm on your phone and terminate the Pod by hand."
fi

command -v nvidia-smi >/dev/null || fail "no NVIDIA driver; terminate this Pod"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)"
[[ "$GPUS" -eq 2 ]] || fail "expected 2 GPUs, found $GPUS; terminate this Pod"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
[[ "${DRIVER%%.*}" -ge 580 ]] || fail "driver $DRIVER is too old for CUDA 13; terminate this Pod"

command -v uv >/dev/null || python3 -m pip install -q uv
[[ -d "$VENV" ]] || uv venv -q --python 3.12 "$VENV"
echo "Installing vLLM $VLLM_VERSION (several GB)..."
uv pip install -q --python "$VENV/bin/python" "vllm==$VLLM_VERSION"

echo "Downloading $MODEL (15 GB)..."
"$VENV/bin/hf" download "$MODEL" --revision "$REVISION" --quiet

"$VENV/bin/python" -c "import torch; assert torch.cuda.device_count() == 2, 'PyTorch cannot use both GPUs'"
echo "READY. Continue with step 4 of the guide."
