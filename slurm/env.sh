# Sourced by job_body.sh: CUDA module and cache folders.
if command -v module >/dev/null 2>&1; then
    module load "${CUDA_MODULE:-CUDA/12.8.0}" || echo "[env.sh] CUDA module not found. Set CUDA_MODULE in pipeline.env" >&2
fi

# Model weights: persistent and shared, so every model is downloaded only once.
export HF_HOME="${HF_CACHE_ROOT_OVERRIDE:-${HF_HOME:-$HOME/.cache/huggingface}}"
# Compiled kernels: small and node-specific, therefore on the local disk.
_local="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/${USER:-user}/adapt-analyse${SLURM_JOB_ID:+/$SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$_local/triton" TORCH_HOME="$_local/torch"
export HF_HUB_DISABLE_XET=1
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCH_HOME"
