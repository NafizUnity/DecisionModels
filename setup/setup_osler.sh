#!/usr/bin/env bash
# Osler-9B (abhinand/Osler-9B) environment: an unchanged copy of the Drex env (realdata-drex): torch 2.15, transformers
# 5.17.0 (Osler's pin), flash-linear-attention 0.6.0. Osler's requirements.txt pins flash-linear-attention 0.5.2
# (validated on ROCm with torch 2.13), but 0.5.2's kernels do not load on this env's triton 3.9 (triton.autotune:
# "key contains names that are not kernel arguments: BT"), so Osler runs on Drex's 0.6.0. realdata-drex itself is not
# changed. Needs DREX set up first (bash realdata_setup.sh with DREX in RUN_MODELS).
set -Eeuo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME

PROJECT_ARG="${1:?usage: bash setup_osler.sh MODELS_DIR (main.py setup-envs passes it)}"
mkdir -p "$PROJECT_ARG"
PROJECT_DIR="$(cd "$PROJECT_ARG" && pwd)"
: "${CHECKPOINT_REVISION:?CHECKPOINT_REVISION is required}"
ENV_NAME="${ENV_NAME:-realdata-osler}"
SOURCE_ENV="realdata-drex"
LOG_DIR="$PROJECT_DIR/setup_logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/osler_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
on_error() { local rc=$?; echo "[$(date +%H:%M:%S)] FAILED (exit $rc) at line $1: $2"; echo "Full log: $LOG"; }
trap 'on_error "$LINENO" "$BASH_COMMAND"' ERR
step() { echo; echo "[$(date +%H:%M:%S)] STEP: $*"; }
die() { echo "[$(date +%H:%M:%S)] STOPPED: $*"; echo "Full log: $LOG"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/checkpoint.sh"

step "Osler-9B environment setup (project: $PROJECT_DIR, env: $ENV_NAME from $SOURCE_ENV, log: $LOG)"
command -v conda >/dev/null || die "conda is required (Miniforge or Miniconda)"
eval "$(conda shell.bash hook)"

ENV_LIST="$(conda env list | awk '{print $1}')"   # captured first: grep -q closing the pipe early would trip pipefail
if grep -qx "$ENV_NAME" <<<"$ENV_LIST"; then
    echo "Env $ENV_NAME already exists; reusing it"
else
    grep -qx "$SOURCE_ENV" <<<"$ENV_LIST" || die "$SOURCE_ENV not found: set up DREX first (its env is copied, not changed)"
    step "Copying $SOURCE_ENV to $ENV_NAME (conda create --clone; $SOURCE_ENV is only read)"
    conda create -y --clone "$SOURCE_ENV" -n "$ENV_NAME"
fi
set +u
conda activate "$ENV_NAME"
set -u
[ "$(basename "$CONDA_PREFIX")" = "$ENV_NAME" ] || die "activated $CONDA_PREFIX, not $ENV_NAME"
echo "python: $(command -v python)"

step "flash-linear-attention 0.6.0, as in $SOURCE_ENV (no change on a fresh copy; undoes an earlier 0.5.2 install)"
python -m pip install -c "$TESTED" "flash-linear-attention==0.6.0" "fla-core==0.6.0"

get_checkpoint abhinand/Osler-9B osler-9b   # about 17 GB

step "Verifying imports in a fresh interpreter"
OSLER_DIR="$PROJECT_DIR/osler-9b" python - <<'PY'
import os, sys
from importlib import metadata
import torch, transformers
assert transformers.__version__ == "5.17.0", transformers.__version__
assert metadata.version("flash-linear-attention") == "0.6.0", metadata.version("flash-linear-attention")
assert torch.cuda.is_available(), "driver too old for this PyTorch build or GPU not visible"
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ["OSLER_DIR"])
import fla, d3_runtime, d3_format  # noqa: F401,E401
print("OK: torch", torch.__version__, "| transformers", transformers.__version__, "| fla", metadata.version("flash-linear-attention"))
PY

compare_tested

step "Done: env $ENV_NAME is ready; checkpoint at $PROJECT_DIR/osler-9b."
