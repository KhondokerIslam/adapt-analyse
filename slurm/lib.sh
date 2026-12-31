# Sourced by the submit scripts. Finds the settings and submits job arrays.
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$CODE_DIR/pipeline.env" ] || { echo "Copy pipeline.env.example to pipeline.env and adjust it first." >&2; exit 1; }
source "$CODE_DIR/pipeline.env"
[ -n "${RUN_DIR_OVERRIDE:-}" ] && RUN_DIR="$RUN_DIR_OVERRIDE"
export CODE_DIR RUN_DIR VENV_PATH HF_CACHE_ROOT_OVERRIDE CUDA_MODULE="${CUDA_MODULE:-CUDA/12.8.0}"
PARTITION=${PARTITION:-RTXA6000}
CPU_PARTITION=${CPU_PARTITION:-$PARTITION}
QWEN=Qwen/Qwen2.5-7B-Instruct
LLAMA=meta-llama/Llama-3.1-8B-Instruct
MODELS=("$QWEN" "$LLAMA")
JUDGES=(Qwen/Qwen2.5-72B-Instruct meta-llama/Llama-3.3-70B-Instruct meta-llama/Llama-3.1-70B-Instruct)
[ -f "$RUN_DIR/ready" ] || { echo "Run first: bash slurm/0_check.sh" >&2; exit 1; }
mkdir -p "$RUN_DIR"/{logs,jobs}

# submit NAME GPUS MEM TIME MAX_PARALLEL "AFTER ..." < job lines (one task per line)
# AFTER = names of earlier arrays. Arrays that already ended are ignored; the step then
# checks its own inputs. LOCAL=1 runs everything here, one task after the other.
submit() {
    local name=$1 gpus=$2 mem=$3 time=$4 max=$5 after=$6 list n id a prev dep=() deps=""
    list="$RUN_DIR/jobs/$name.list"
    grep -v '^[[:space:]]*$' > "$list"
    n=$(wc -l < "$list")
    if [ "${LOCAL:-0}" = 1 ]; then
        echo "=== $name ($n tasks, local)"
        for ((a = 0; a < n; a++)); do
            JOBS_FILE="$list" SLURM_ARRAY_TASK_ID=$a bash "$CODE_DIR/slurm/array.sh" > "$RUN_DIR/logs/${name}_$a.out" 2>&1 \
                || { echo "FAILED $name task $a:"; tail -25 "$RUN_DIR/logs/${name}_$a.out"; exit 1; }
        done
        return
    fi
    for a in $after; do
        prev=$(cat "$RUN_DIR/jobs/$a.id" 2>/dev/null || true)
        if [ -n "$prev" ] && [ -n "$(squeue -h -j "$prev" 2>/dev/null)" ]; then deps+="${deps:+,}afterok:$prev"; fi
    done
    [ -n "$deps" ] && dep=(--dependency="$deps" --kill-on-invalid-dep=yes)
    local gpu=() part=$CPU_PARTITION
    [ "$gpus" -gt 0 ] && { gpu=(--gpus-per-task="$gpus"); part=$PARTITION; }
    id=$(JOBS_FILE="$list" sbatch --parsable --job-name="adapt_$name" --partition="$part" --ntasks=1 --cpus-per-task=8 \
        --mem="$mem" --time="$time" --array="0-$((n - 1))%$max" --chdir="$RUN_DIR" --export=ALL \
        --mail-type=FAIL ${MAIL_USER:+--mail-user="$MAIL_USER"} \
        --output="$RUN_DIR/logs/${name}_%A_%a.out" --error="$RUN_DIR/logs/${name}_%A_%a.out" \
        ${gpu[@]+"${gpu[@]}"} ${dep[@]+"${dep[@]}"} "$CODE_DIR/slurm/array.sh")
    id=${id%%;*}
    echo "$id" > "$RUN_DIR/jobs/$name.id"
    printf '%-14s job %-10s %2d task(s)%s\n' "$name" "$id" "$n" "${deps:+  after $deps}"
}
