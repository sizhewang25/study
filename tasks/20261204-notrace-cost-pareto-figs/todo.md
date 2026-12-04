# Paper cost and Pareto figures from timings taken without tracemalloc: Todo

## Execution constraints (decided 2026-12-04)

- **Re-time LOSO only, on this machine.** Use `-j 16`, one single-threaded job per logical CPU, with BLAS and OpenMP threads pinned to 1. The mesh keeps its 2026-11-07 timings in `v2-notrace`, taken at `-j 8`.
  - This machine has 8 physical cores with hyperthreading, so at `-j 16` LOSO is timed under heavier load than the mesh was. Part of any seen/unseen runtime gap is that load, and report.md must say so wherever a seen/unseen runtime ratio appears.
- **TF (`pro-as0{1,2,3}-weighted`) runs on the TF machine.** Its data is not here. Use the same script, also at `-j 16`. Nothing is run there from this machine.

## Phase 0: Setup and discovery
- [x] Read plan.md and memory `finding_tracemalloc_inflated_runtime.md`.
- [x] `configs/pro-as0{1,2,3}-loso.yaml` resolve their inputs, which are already materialized under `inputs/benchmark/v2/generic_csv/pro-as0X-loso/`, and none of them pins `outputs_root`.
- [x] Job counts per network:
  - LOSO: 7 combos × 20/22/23 sites, so 140, 154 and 161 `run_combo` jobs.
  - TF: 5 combos × 5 folds, so 25 jobs.
  - The traced LOSO took about 3.5 h per network.
- [x] Runtime readers, all defaulting to `outputs/benchmark/v2`:
  - `plot-cost-box` and `plot-pareto`.
  - `paper_stats.py`, which gets its runtimes from the cost and Pareto CSVs but also loads runs from `--outputs-root`.
  - `paper_values`, through `common.py:37`.
- [x] `check-timing` tests only that the `*_alloc_peak_bytes` columns are NULL. It does not detect load or oversubscription.
- [x] tracemalloc was removed in commit `23abddb` (2026-11-09). Any machine that re-times must have it checked out.
- [x] List the timing and heap columns of `targets.parquet` from `scripts/benchmark/v2/schema.py`. The identity check excludes exactly these columns: `*_ms` and `*_{alloc,heap,rss}_peak_bytes`. Every other column must match, nested per-VP columns included.
- [x] Confirm that no step below writes to `outputs/benchmark/v2/`.

## Phase 1: Scripts (used on both machines)
- [x] `retime_notrace.sh CONFIG...`, in this task directory:
  - Put `.venv/bin` on `PATH`.
  - Export `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `NUMEXPR_NUM_THREADS=1`.
  - Run snakemake once per config, one network at a time: `--config outputs_root=outputs/benchmark/v2-notrace -j 16`.
  - Log each network's wall time to `logs/`.
  - Then run `check-timing --outputs-root outputs/benchmark/v2-notrace` on the runs it re-timed.
  - Guards: refuse unless `23abddb` is an ancestor of HEAD, and refuse any output root under `outputs/benchmark/v2/`.
- [x] `check_pred_identity.py RUN_ID`, in this task directory:
  - For each (fold, combo), compare `targets.parquet` in `v2` and `v2-notrace` on every non-timing column, with exact equality after sorting by `tg_id`.
  - Print one line per combo, and exit 1 if anything differs.

## Phase 2: Re-time LOSO on this machine (`-j 16`)
- [x] Run pro-as01-loso in the background. Record its wall time and extrapolate the time for AS-B and AS-C.
- [x] Check prediction identity for pro-as01-loso.
- [x] Run pro-as02-loso, then pro-as03-loso, one at a time. Check identity after each.
- [x] Run `check-timing --outputs-root outputs/benchmark/v2-notrace` on the 3 mesh and 3 LOSO runs. It must pass.

## Phase 3: Config and script
- [x] `configs/groups/pro-paper.yaml`: add `outputs-root: outputs/benchmark/v2-notrace` under `plot-cost-box` and `plot-pareto`.
- [x] `scripts/analysis/v5/create_paper_artifacts.sh`:
  - Add one variable, `BENCH_ROOT=outputs/benchmark/v2-notrace`, and pass it to the preflight `check-timing` and to `paper_stats`.
  - Update the re-time recipe in the header comment to name that root and `-j 16`.
- [x] `configs/groups/pro-tf.yaml`: add the same line under `plot-pareto`, commented out, with a note that it waits for the TF rerun.
- [x] `scripts/analysis/v5/create_tf_artifacts.sh`: use the same `BENCH_ROOT` pattern for its `check-timing`, gated so the TF machine can switch it on.
  - As built, both scripts read `BENCH_ROOT` from the group file's `outputs-root` under `plot-pareto` / `plot-cost-box`. They refuse if the two disagree, and default to `v2` when neither is set. So uncommenting the `pro-tf.yaml` line switches the TF figure, `check-timing` and `paper_stats` together.
- [x] Run the v5 tests: `tests/test_groups.py`, `test_cost.py` and `test_cross.py`. All 57 passed.
- [x] `modules/paper_figures.py`: register `pareto.cell.unseen` again, since the paper's Fig. pareto (c) still includes it.

## Phase 4: Rebuild and hand off
- [x] Rerun `plot-cost-box` and `plot-pareto` with `--group pro-paper`, then refresh `outputs/paper/{pdf,json}` with `publish-paper-figs --group pro-paper`.
- [x] Copy `cost_box.pooled.heap.pdf`, `pareto.cell.seen.pdf` and `pareto.cell.unseen.pdf` into `../cbg-benchmark-paper/figs/`. Do not commit there.

## Phase 5: TF-machine recipe (write into report.md; the user runs it)
- [x] Recipe (now the reminder block at the top of report.md):
  1. `git pull`, so the checkout includes `23abddb` and this task's scripts.
  2. Run `retime_notrace.sh configs/pro-as0{1,2,3}-weighted.yaml` with `-j 16`, into an empty `v2-notrace/pro-as0X-weighted`.
  3. Uncomment the `pro-tf.yaml` line.
  4. Run `create_tf_artifacts.sh`, or only `plot-pareto --group pro-tf`.
  5. Copy nothing back (TF data stays on the TF machine). Its numbers come back by transcription, through task `20261204-tf-paper-values-transcribe`.
- [x] Caveats to record:
  - The TF panel stays inflated until that run lands.
  - paper_stats' "mesh / TF runtime drop" compares two machines. If their CPUs differ, the ratio mixes the hardware difference with the effect of fewer VPs.

## Phase 6: Verification
- [x] Cost matches the existing `v2-notrace` mesh:
  - Medians: 3.83 ms / 12.0 ms / 44.2 ms / 1.26 s.
  - Core-hours: 1.30 / 3.97 / 13.5 / 1,292.
  - Heap: 24.05 / 3.14 MB.
- [x] Pareto seen panel: the x-positions equal the cost-box medians, and the accuracies are unchanged from plan.md.
- [x] Pareto unseen panel: the accuracies are unchanged from `v2`. Record the new runtimes, the frontier and the picks, and flag any change in frontier membership.
- [x] Render all 3 PDFs and look at them. The axis range must still fit, and no label may be clipped.
- [x] Fill report.md:
  - LOSO wall times, and the output of the identity check and of check-timing.
  - The paper numbers from plan.md's Approach, step 5, each with its source file.
  - The note that LOSO (`-j 16`) and mesh (`-j 8`) were timed under different loads.

## Open: waits on the TF machine (user)
- [ ] Re-time pro-as0{1,2,3}-weighted and rebuild `pareto.cell.seen.tf` there. Transcribe the runtimes through `20261204-tf-paper-values-transcribe`, with no file copy. How the TF PDF reaches the paper is the author's call. See the reminder block in report.md.
- [ ] Decide whether to re-time LOSO at `-j 8` (about 35 min), so the seen and uncovered panels are timed under the same load. The `-j 16` penalty is a measured 1.67×.
