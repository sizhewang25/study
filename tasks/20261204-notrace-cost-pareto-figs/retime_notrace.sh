#!/usr/bin/env bash
# Re-time benchmark runs without tracemalloc, into a separate outputs root.
#
#   tasks/20261204-notrace-cost-pareto-figs/retime_notrace.sh configs/pro-as01-loso.yaml [more configs...]
#
# Environment (all optional):
#   JOBS=16                                  concurrent jobs (one single-threaded job per CPU)
#   OUT_ROOT=outputs/benchmark/v2-notrace    where the re-timed runs go
#
# One network at a time, so the networks never compete for cores. BLAS and
# OpenMP pools are pinned to one thread, so each snakemake job is one
# single-threaded process: JOBS jobs = JOBS busy CPUs. Inputs are reused from
# the config's inputs_root; only run_combo + summarize run in an empty OUT_ROOT.
# Ends with `check-timing` on every run it re-timed. Used on this machine
# (LOSO) and on the TF machine (pro-as0X-weighted).
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PATH="$REPO/.venv/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

JOBS=${JOBS:-16}
OUT_ROOT=${OUT_ROOT:-outputs/benchmark/v2-notrace}
LOG_DIR="$REPO/tasks/20261204-notrace-cost-pareto-figs/logs"

[ "$#" -gt 0 ] || { echo "usage: $0 CONFIG..." >&2; exit 2; }

# Guard 1: the benchmark must be the one without tracemalloc in its timed stages.
if ! git merge-base --is-ancestor 23abddb HEAD; then
  echo "refusing: HEAD does not contain 23abddb (tracemalloc removed); git pull first" >&2
  exit 1
fi
# Guard 2: never write into the traced reference root.
case "$(realpath -m "$OUT_ROOT")" in
  "$(realpath -m outputs/benchmark/v2)"|"$(realpath -m outputs/benchmark/v2)"/*)
    echo "refusing: OUT_ROOT=$OUT_ROOT is the traced reference root" >&2; exit 1 ;;
esac

mkdir -p "$LOG_DIR"
RUN_IDS=()
for cfg in "$@"; do
  [ -f "$cfg" ] || { echo "no such config: $cfg" >&2; exit 1; }
  rid=$(python -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["run_id"])' "$cfg")
  RUN_IDS+=("$rid")
  log="$LOG_DIR/$rid.snakemake.log"
  echo "[$(date -Is)] $rid: snakemake -j $JOBS -> $OUT_ROOT (log: $log)"
  t0=$(date +%s)
  snakemake -s scripts/benchmark/v2/Snakefile --configfile "$cfg" \
      --config outputs_root="$OUT_ROOT" -j "$JOBS" --keep-going >"$log" 2>&1
  t1=$(date +%s)
  wall=$((t1 - t0))
  printf '%s\t%s\tjobs=%s\twall_s=%d\twall=%dh%02dm\n' "$(date -Is)" "$rid" "$JOBS" "$wall" \
      $((wall / 3600)) $(((wall % 3600) / 60)) | tee -a "$LOG_DIR/walltimes.tsv"
done

python -m scripts.analysis.v5.cli check-timing --outputs-root "$OUT_ROOT" \
    $(printf -- '--run-id %s ' "${RUN_IDS[@]}")
