#!/usr/bin/env bash
#
# Build the traffic-filtered (TF) figures: error CDF, outcome bars (bounded,
# unbounded and by VP count 1 / 2 / 3+), Pareto frontier (unbounded and bounded)
# and the VP-count distribution with its has-X / no-X split, seen sites only.
#
#   ./create_tf_artifacts.sh                         # build into outputs/analysis/v5
#   ./create_tf_artifacts.sh --group ID              # another group file (default pro-tf)
#   ./create_tf_artifacts.sh --analysis-root DIR     # build somewhere else (a sandbox)
#   ./create_tf_artifacts.sh --copy-figs DIR         # ...then copy the TF PDFs in, paper names
#
# The last step, publish-paper-figs, writes the paper's three TF figures
# (error_cdf.pooled.tf, outcome_bars.unbounded.pooled.tf, pareto.cell.seen.tf)
# to outputs/paper/pdf/, with provenance and data in outputs/paper/json/. Then
# tf_export writes the paper's TF aggregates (_cross/paper/<group>/tf_export.json)
# and prints them as a sheet at the very end.
#
# Run on the TF machine: the pro-as0X-weighted runs and their source CSVs are
# there, and the committed configs carry placeholder paths. Flags live in
# configs/groups/$GROUP.yaml; this script only orders the calls.
#
# Only the has-X split opens the edge CSV: its flag comes from plot-pni-gap and
# report-sp-pni-cells per run, which read it. A TF run filtering on the fly has
# no edge file of its own, so that one figure fails there and the rest build.
# build-answer-space needs the run's pre-filter mesh (`mesh_csv_path`): a TF
# run's cells are its mesh's.
#
# Prerequisite: the benchmark runs themselves (this script only reads them).
# Runtimes are quotable only from runs benchmarked after 2026-11-07, when the
# benchmark stopped timing under tracemalloc (3-7x slower); the `preflight`
# section's `check-timing` fails on older runs. Snakemake skips cells already
# on disk, so re-time a run into a fresh root with
#   tasks/20261204-notrace-cost-pareto-figs/retime_notrace.sh configs/<run>.yaml
# (outputs/benchmark/v2-notrace, -j 16, one single-threaded job per CPU), then
# uncomment `outputs-root` under plot-pareto in the group file: BENCH_ROOT
# below, and so check-timing and paper_stats, follow it.
# Predictions are unchanged by the re-run; only the timing and heap columns are.
#
# Deliberately NOT `set -e`, as in create_paper_artifacts.sh: failures are
# collected and summarised, and the script exits non-zero if any occurred.

REPO=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$REPO" || exit 1
export PATH="$REPO/.venv/bin:$PATH"     # the CLI is invoked as bare `python`

V5="python -m scripts.analysis.v5.cli"
GROUP=pro-tf

ROOT_ARGS=()
ANALYSIS_ROOT=outputs/analysis/v5
COPY_DIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --group)         GROUP=$2; shift 2 ;;
    --analysis-root) ROOT_ARGS=(--analysis-root "$2"); ANALYSIS_ROOT=$2; shift 2 ;;
    --copy-figs)     COPY_DIR=$2; shift 2 ;;
    *)
      echo "create_tf_artifacts.sh: unknown argument: $1" >&2
      echo "usage: $0 [--group ID] [--analysis-root DIR] [--copy-figs DIR]" >&2
      exit 2 ;;
  esac
done

mapfile -t SEEN < <(python -c 'import sys
from scripts.analysis.v5.modules.labels import group_members, load_group
print("\n".join(group_members(load_group(sys.argv[1]), "seen")))' "$GROUP") || exit 1
if [ "${#SEEN[@]}" -eq 0 ]; then
  echo "group $GROUP has no seen runs" >&2
  exit 1
fi

# The benchmark root the runtime figures read, declared once in the group file
# (`outputs-root` under plot-pareto / plot-cost-box; they must agree), else the
# CLI default. check-timing and paper_stats read the same root, so a traced run
# under it fails the preflight instead of building silently.
BENCH_ROOT=$(python -c 'import sys
from scripts.analysis.v5.modules.labels import load_group
a = load_group(sys.argv[1]).get("analysis") or {}
roots = {c: (a.get(c) or {}).get("outputs-root") for c in ("plot-cost-box", "plot-pareto")}
roots = {c: r for c, r in roots.items() if r}
if len(set(roots.values())) > 1:
    sys.exit(f"group {sys.argv[1]}: runtime commands disagree on outputs-root: {roots}")
print(next(iter(roots.values()), "outputs/benchmark/v2"))' "$GROUP") || exit 1
echo "benchmark root for runtimes: $BENCH_ROOT"

FAILED=()
N_OK=0

run() {
  local label=$1; shift
  local rc=0
  "$@" ${ROOT_ARGS[@]+"${ROOT_ARGS[@]}"} || rc=$?
  if [ "$rc" -eq 0 ]; then N_OK=$((N_OK + 1)); else FAILED+=("$label"); fi
  return "$rc"
}
grun() { run "$1" $V5 "$1" --group "$GROUP"; }
section() { printf '\n==================== %s ====================\n' "$1"; }

# The Pareto x axis quotes runtimes: runs benchmarked before 2026-11-07 timed
# every stage under tracemalloc (inflated 3-7x). Fails until they are re-run;
# the rest still builds.
section "preflight"
run check-timing $V5 check-timing --outputs-root "$BENCH_ROOT" $(printf -- '--run-id %s ' "${SEEN[@]}")

# Per run, without --group: every figure below reads each run's labels.
section "prerequisites"
for r in "${SEEN[@]}"; do
  if run "build-answer-space $r" $V5 build-answer-space --run-id "$r"; then
    if run "classify $r" $V5 classify --run-id "$r"; then
      # The has-X flag for plot-vp-obs-has-x.
      if run "plot-pni-gap $r" $V5 plot-pni-gap --run-id "$r"; then
        run "report-sp-pni-cells $r" $V5 report-sp-pni-cells --run-id "$r"
      fi
    fi
  fi
done

section "figures"
grun plot-error-cdf       # error_cdf.pooled.norm.cut
grun plot-outcome-bars    # outcome_bars{,.unbounded,.vp}.pooled (bounded, unbounded, by VP count)
grun plot-pareto          # pareto.cell.seen (unbounded), pareto.bounded.seen
# (2026-12-04: the Pareto panel is now short and wide, 1.75 x 1.0 in at 7-7.5 pt,
# as pro-paper's; pareto.cell.seen.tf must be rebuilt here to match Fig. pareto.)
grun plot-vp-obs-hist     # vp_obs_hist{,.pooled}
grun plot-vp-obs-has-x    # vp_obs_has_x{,.pooled}

# Every traffic-filtered number the paper quotes (App. E, §8's TF run-in and
# tab:sota row, §1's key finding), by paper section, in
# _cross/paper/<group>/paper_stats.json. Comparisons against the mesh read the
# pro-paper artifacts when this machine has them, else say where to take them.
section "data report"
if [ -f scripts/analysis/v5/paper_stats.py ]; then   # a one-off for the draft, not in git
  run paper-stats python -m scripts.analysis.v5.paper_stats --group "$GROUP" --outputs-root "$BENCH_ROOT"
else
  echo "(paper_stats.py not checked out; skipped)"
fi

# The paper's TF figures under their paper names (registry: modules/paper_figures.py).
section "paper figures"
PUB_ARGS=()
[ -n "$COPY_DIR" ] && PUB_ARGS+=(--copy-to "$COPY_DIR")
run publish-paper-figs $V5 publish-paper-figs --group "$GROUP" ${PUB_ARGS[@]+"${PUB_ARGS[@]}"}

# The aggregates the paper needs (Table 3's traffic column, §5.6, Fig. pareto (b)),
# as JSON plus a sheet, read off the screen below. Nothing is copied off this machine.
section "tf export"
run tf-export python -m scripts.analysis.v5.tf_export --group "$GROUP" --analysis-root "$ANALYSIS_ROOT"

printf '\n==================== summary ====================\n'
printf 'commands ok: %d   failed: %d\n' "$N_OK" "${#FAILED[@]}"
SHEET="$ANALYSIS_ROOT/_cross/paper/$GROUP/tf_export.txt"
[ -f "$SHEET" ] && { printf '\n==================== tf export sheet ====================\n'; cat "$SHEET"; }
if [ "${#FAILED[@]}" -gt 0 ]; then
  printf '\nfailed:\n'
  printf '  %s\n' "${FAILED[@]}"
  exit 1
fi
