# Paper cost and Pareto figures from timings taken without tracemalloc: Report

**Status**: In Progress (this machine's part done; TF panel waits on the TF machine)
**Created**: 2026-12-04
**Last Updated**: 2026-12-04

## Reminder: work division, the TF-machine to-dos, and their impact

**Who runs what**

| Where | Runs | Jobs | Root |
|---|---|---|---|
| This machine (8 physical cores, 16 threads) | pro-as0{1,2,3}-loso, one network at a time | `-j 16`, BLAS/OMP threads = 1 | `outputs/benchmark/v2-notrace` |
| This machine | mesh: **not re-timed**; keeps the 2026-11-07 timings, taken at `-j 8` | n/a | `outputs/benchmark/v2-notrace` |
| TF machine (the user runs it) | pro-as0{1,2,3}-weighted | `-j 16`, BLAS/OMP threads = 1 | `outputs/benchmark/v2-notrace` |

**To-dos on the TF machine** (open until the TF numbers land)

- [ ] `git pull` on `main`.
- [ ] `scripts/analysis/v5/run_tf.sh`. It re-times the three weighted runs with one job per physical core, builds the TF artifacts, and prints the `tf_export` sheet last. `pro-tf.yaml` already points `plot-pareto` at `v2-notrace`.
- [ ] Read the sheet off the screen. **Copy nothing back**: no push, no scp, no PDF (memory `project_tf_data_stays_on_tf_machine`). Fig. pareto (b) gets redrawn on this machine from the transcribed numbers.

**What this costs the numbers**

- **Seen vs unseen runtimes come from different loads, and this is measured: it is about 1.67×.** LOSO ran two jobs per physical core (`-j 16`), and the mesh ran one (`-j 8`). A diagnostic re-time of AS-C LOSO at `-j 8` puts the hyperthreading penalty at 1.63 to 1.70× for every method (see Findings). Within the unseen panel the ratios between methods and the frontier are unaffected, because every method is slowed alike. Any unseen-vs-seen runtime comparison is not: divide unseen runtimes by about 1.67 before comparing them with seen ones. The alternative is to re-time LOSO at `-j 8`, which takes about 35 min.
- **The same applies on the TF machine.** If its 16 CPUs are 8 cores with hyperthreading, `-j 16` slows TF runtimes by about 1.67× against the `-j 8` mesh, and the "mesh / TF runtime drop" comes out too small by that factor. Check `lscpu` there first (`Thread(s) per core: 2` means hyperthreading).
- **The TF panel stays inflated** (traced) until the TF machine reruns. Mesh runtimes must not stand in for it, because TF TGs have fewer VPs.
- **The "mesh / TF runtime drop" in paper_stats compares two machines.** If their CPUs differ, the ratio mixes hardware with the effect of fewer VPs.
- **Accuracy is unaffected.** The predictions must be identical, and `check_pred_identity.py` verifies that.

## Summary

This machine's part is done.
- **LOSO re-time.** The 3 LOSO runs are re-timed without tracemalloc into `outputs/benchmark/v2-notrace` at `-j 16`. All 455 combos predict exactly what the traced runs did, and `check-timing` passes on all 6 mesh and LOSO runs.
- **Configs and scripts.** `pro-paper.yaml` pins `outputs-root: outputs/benchmark/v2-notrace` for `plot-cost-box` and `plot-pareto`. Both artifact scripts now read their `BENCH_ROOT` from the group file, and hand it to `check-timing` and `paper_stats`.
- **Rebuild.** The cost box and both pro-paper Pareto panels are rebuilt and published to `outputs/paper/`, and copied into `../cbg-benchmark-paper/figs/` without a commit.
- **Registry fix.** `pareto.cell.unseen` had dropped out of the figure registry although the paper still includes it (Fig. pareto (c)), so I added it back.
- **Still open: the TF panel.** It is still traced until the TF machine reruns.

## Findings

**LOSO wall times** at `-j 16` (logs/walltimes.tsv):

| Run | Jobs | Wall time |
|---|---|---|
| pro-as01-loso | 140 | 9m59s |
| pro-as02-loso | 154 | 18m33s |
| pro-as03-loso | 161 | 3m38s |

All three took 32 min in total, against about 3.5 h per network for the traced runs. AS-B is the heavy network: OCT-H's summed compute there is 48.8 min, against 14.7 min for AS-A and 9.3 min for AS-C.

**Prediction identity** (`check_pred_identity.py`): 140/140, 154/154 and 161/161 combos are identical on every column except the timing and heap ones. The checker was validated first: it passes on the mesh runs, and it catches a 1e-12 shift in `pred_lat`.

**check-timing** (`--outputs-root outputs/benchmark/v2-notrace`, all 6 runs): `timing ok: no run of 6 was timed with tracemalloc on`.

**Cost box** (`outputs/analysis/v5/_cross/cost/pro-paper.seen/`) reproduces plan.md exactly. It reads only the mesh, so LOSO does not enter it.
- **Median per TG:** SOI 3.83 ms, VAN 12.0 ms, SPO 44.2 ms, OCT-H 1.26 s. OCT-H's p95 is 16.4 s and its mean 4.65 s.
- **Core-hours for 1M IPs:** 1.30 / 3.97 / 13.5 / 1,292.
- **Heap:** OCT-H 24.05 MB; the geometric-centroid overlay 3.14 MB.
- **The PDF text** is identical to the paper copy fixed by hand on 2026-12-04.

**Pareto** (`outputs/analysis/v5/_cross/pareto/pro-paper/pareto.csv`):
- **Accuracy:** every accuracy column (acc, min/max, dataset mean, spread, lead over S-P) is identical to the traced build.
- **Frontier:** membership is unchanged in all 4 panels.
  - Seen cell: S-P → SOI → SPO → OCT-H.
  - Unseen cell: S-P → SOI → SPO. OCT-H is off the frontier, as before.

| Median runtime per TG (ms) | seen traced | seen clean | unseen traced | unseen clean (`-j 16`) |
|---|---|---|---|---|
| SOI | 23.0 | 3.83 | 24.2 | 6.77 |
| VAN | 84.2 | 12.0 | 79.5 | 20.2 |
| SPO | 171.6 | 44.2 | 176.9 | 82.4 |
| OCT-H | 4,937 | 1,265 | 2,316 | 751 |

**Diagnostic: the load effect of `-j 16`.** I re-timed AS-C LOSO at `-j 8` into the scratchpad. This was a diagnostic only, and nothing from it is published. Median per TG:

| AS-C | mesh `-j 8` | LOSO `-j 8` | LOSO `-j 16` | `-j 16` / `-j 8` | LOSO / mesh at `-j 8` |
|---|---|---|---|---|---|
| SOI | 4.12 ms | 3.91 ms | 6.53 ms | 1.67 | 0.95 |
| VAN | 9.43 ms | 8.59 ms | 14.60 ms | 1.70 | 0.91 |
| SPO | 41.4 ms | 49.4 ms | 83.4 ms | 1.69 | 1.19 |
| OCT-H | 1,122 ms | 317 ms | 519 ms | 1.63 | 0.28 |

- **The slowdown is load, not sites.** At equal load, the light methods cost about the same on unseen sites as on seen ones, so the 1.7 to 1.9× seen→unseen jump in the table above comes from hyperthreading.
- **OCT-H is cheaper on unseen sites.** The leave-one-site-out calibration gives different annuli, which makes the MTL cheaper.
- **Throughput is almost the same** at both settings (AS-C wall time: 218 s at `-j 16`, 245 s at `-j 8`), so `-j 16` buys little speed and costs about 1.67× per TG.

### Numbers for the paper

| Quantity | Old (traced) | New (no tracemalloc) | Source file |
|---|---|---|---|
| Cores for a daily 1M-IP refresh, OCT-H | "about 55" in the paper | 53.9 (1,292 / 24) | cost_box.pooled.heap.extrapolation.csv |
| OCT-H / SPO median runtime, seen | 28.8× | 28.6× | pareto.pairs.csv |
| OCT-H / SPO median runtime, unseen | 13.1× | 9.1×. rq4-selection.tex:12 ("about an order of magnitude slower") still holds. | pareto.pairs.csv |
| SPO / SOI median runtime, seen / unseen | 7.5× / 7.3× | 11.5× / 12.2× | pareto.csv (runtime_ratio_vs_frontier_prev) |
| OCT-H / SOI median runtime, bounded seen | 215× | 330× | pareto.csv |
| OCT-H median runtime, unseen | 2.3 s | 0.75 s (`-j 16`; about 0.45 s at `-j 8`, extrapolating the AS-C probe's 1.63×) | pareto.csv |
| SOI / VAN / SPO median, unseen | 24 / 79 / 177 ms | 6.8 / 20 / 82 ms (`-j 16`) | pareto.csv |
| Pareto frontier, seen cell | S-P, SOI, SPO, OCT-H | unchanged | pareto.csv |
| Pareto frontier, unseen cell | S-P, SOI, SPO | unchanged | pareto.csv |
| Pareto frontier, TF | (traced) | waits on the TF machine | |
| Cost-box medians, core-hours, heap | see plan.md | identical to plan.md | cost_box.pooled.heap{,.extrapolation}.csv |

The paper text already says about `\new{54}` cores (rq4-selection.tex, Takeaways). Every paper runtime ratio inside one panel stays valid. A sentence comparing seen and unseen runtimes would need the about 1.67× load caveat.

### TF-machine recipe

See the reminder block at the top. In short:
1. Run `lscpu`.
2. `git pull`.
3. Run `retime_notrace.sh` on the 3 `pro-as0X-weighted` configs. Set `JOBS=` to override the default of 16.
4. Uncomment the `pro-tf.yaml` line.
5. Run `create_tf_artifacts.sh`.
6. Transcribe the numbers through `20261204-tf-paper-values-transcribe`. No file copy.

## Other things found

- `tests/test_paper_figures.py::test_registry_is_the_papers_data_figures` fails on two figures that are registered but no longer in the paper: `error_cdf.pooled.tf` and `outcome_bars.unbounded.pooled.tf`. It is unrelated to this task and left as is.
- `publish-paper-figs --check ../cbg-benchmark-paper/figs` lists more figures that differ from the paper's copies: sp_*_scatter, x_cell_rtt.all, step_heading.*, cbg_mech.*.ltd. They predate this task, and none of them was copied.

## Conclusions

The paper's cost box and the label-covered Pareto panel now carry clean runtimes, timed like for like (mesh at `-j 8`). The uncovered panel carries clean runtimes timed at `-j 16`. Its internal ratios and frontier are sound, but its absolute runtimes run about 1.67× high against the seen panel. The TF panel is still traced.
