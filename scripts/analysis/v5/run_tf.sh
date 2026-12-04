#!/usr/bin/env bash
#
# Everything the paper needs from the TF machine, in one command:
#
#   scripts/analysis/v5/run_tf.sh                 # re-time, build, export
#   SKIP_RETIME=1 scripts/analysis/v5/run_tf.sh   # runs already re-timed: build, export
#   JOBS=16 scripts/analysis/v5/run_tf.sh         # override the job count
#
# 1. Re-times pro-as0{1,2,3}-weighted without tracemalloc into
#    outputs/benchmark/v2-notrace (predictions are unchanged; only runtimes are).
#    JOBS defaults to the number of PHYSICAL cores, one single-threaded job per
#    core, as the mesh runs were timed. Two jobs per core (hyperthreading) slow
#    every runtime by about 1.67x.
# 2. Runs create_tf_artifacts.sh: classify, has-X flags, figures (incl. the
#    Pareto panel), then tf_export.
# 3. Prints the export sheet last. Read the numbers off the screen; copy no file
#    off this machine.
#
# Needs the TF runs' local configs (source paths) in place. Takes a few hours
# for step 1; the rest is minutes.

set -uo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO" || exit 1
export PATH="$REPO/.venv/bin:$PATH"

CONFIGS=(configs/pro-as01-weighted.yaml configs/pro-as02-weighted.yaml configs/pro-as03-weighted.yaml)

echo "==================== cpu ===================="
lscpu | grep -E '^(CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):'
PHYS=$(lscpu | awk -F: '/^Core\(s\) per socket/{c=$2} /^Socket\(s\)/{s=$2} END{print c*s}')
export JOBS=${JOBS:-${PHYS:-8}}
echo "jobs: $JOBS"

if [ "${SKIP_RETIME:-0}" != 1 ]; then
  echo "==================== re-time (no tracemalloc) ===================="
  for cfg in "${CONFIGS[@]}"; do
    [ -f "$cfg" ] || { echo "missing $cfg" >&2; exit 1; }
  done
  tasks/20261204-notrace-cost-pareto-figs/retime_notrace.sh "${CONFIGS[@]}" || {
    echo "re-time failed or check-timing flagged traced runs; see tasks/20261204-notrace-cost-pareto-figs/logs/" >&2
    exit 1
  }
fi

echo "==================== artifacts + export ===================="
scripts/analysis/v5/create_tf_artifacts.sh --group pro-tf
