# Project environment: sets RLPD_ROOT from this file's location and routes
# every cache, dataset, and result directory to per-user scratch so nothing
# large lands in the home directory or the repository. Source it before any
# other project command; it is idempotent and safe to re-source. Exported
# values: RLPD_ROOT, RLPD_SCRATCH, uv and XDG cache paths, tool cache paths,
# MuJoCo paths, RLPD_DATA_DIR, D4RL_DATASET_DIR, and RLPD_RESULTS_DIR.
#
# Usage: source scripts/env.sh
# Override: export RLPD_SCRATCH=/path/without/spaces before sourcing.

# This script must be sourced, not executed, so RLPD_ROOT lands in the
# caller's shell; detect execution and refuse with a hint.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "env.sh: source this script instead of executing it" >&2
    exit 1
fi

RLPD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RLPD_ROOT

if [ -z "${RLPD_SCRATCH:-}" ]; then
    RLPD_SCRATCH="$(readlink -f "$HOME/scratch")/rlpd-cache"
fi
case "$RLPD_SCRATCH" in
    *" "*)
        echo "env.sh: RLPD_SCRATCH must not contain spaces:" \
            "$RLPD_SCRATCH" >&2
        return 1
        ;;
esac
export RLPD_SCRATCH

export UV_CACHE_DIR="$RLPD_SCRATCH/uv-cache"
export UV_PYTHON_INSTALL_DIR="$RLPD_SCRATCH/uv-python"
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    export UV_PROJECT_ENVIRONMENT="$RLPD_SCRATCH/venv"
fi
export XDG_CACHE_HOME="$RLPD_SCRATCH/xdg-cache"

export MPLCONFIGDIR="$RLPD_SCRATCH/matplotlib"
export TORCH_HOME="$RLPD_SCRATCH/torch"
export TORCHINDUCTOR_CACHE_DIR="$RLPD_SCRATCH/torchinductor"
export TRITON_CACHE_DIR="$RLPD_SCRATCH/triton"
export CUDA_CACHE_PATH="$RLPD_SCRATCH/cuda-cache"
export HF_HOME="$RLPD_SCRATCH/huggingface"
export IPYTHONDIR="$RLPD_SCRATCH/ipython"
export JUPYTER_CONFIG_DIR="$RLPD_SCRATCH/jupyter/config"
export JUPYTER_DATA_DIR="$RLPD_SCRATCH/jupyter/data"
export JUPYTER_RUNTIME_DIR="$RLPD_SCRATCH/jupyter/runtime"
export WANDB_DIR="$RLPD_SCRATCH/wandb"
export WANDB_MODE=disabled

export MUJOCO_PY_MUJOCO_PATH="$RLPD_SCRATCH/mujoco/mujoco210"
# Prepend the MuJoCo bin directory only once so re-sourcing stays clean.
case ":${LD_LIBRARY_PATH:-}:" in
    *":$MUJOCO_PY_MUJOCO_PATH/bin:"*) ;;
    *)
        export LD_LIBRARY_PATH="$MUJOCO_PY_MUJOCO_PATH/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
esac

export RLPD_DATA_DIR="$RLPD_SCRATCH/data"
export D4RL_DATASET_DIR="$RLPD_DATA_DIR/d4rl"
if [ -z "${RLPD_RESULTS_DIR:-}" ]; then
    RLPD_RESULTS_DIR="$RLPD_SCRATCH/results"
fi
export RLPD_RESULTS_DIR

mkdir -p \
    "$UV_CACHE_DIR" \
    "$UV_PYTHON_INSTALL_DIR" \
    "$XDG_CACHE_HOME" \
    "$MPLCONFIGDIR" \
    "$TORCH_HOME" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$TRITON_CACHE_DIR" \
    "$CUDA_CACHE_PATH" \
    "$HF_HOME" \
    "$IPYTHONDIR" \
    "$JUPYTER_CONFIG_DIR" \
    "$JUPYTER_DATA_DIR" \
    "$JUPYTER_RUNTIME_DIR" \
    "$WANDB_DIR" \
    "$RLPD_SCRATCH/mujoco" \
    "$RLPD_DATA_DIR" \
    "$D4RL_DATASET_DIR" \
    "$RLPD_RESULTS_DIR"
