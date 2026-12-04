# Paper cost and Pareto figures from timings taken without tracemalloc: Plan

## Background

Until 2026-11-07, `scripts/benchmark/v2/instrument.py` ran tracemalloc inside every timed stage. That inflated the per-TG runtimes by 3.9 to 7×. On the 3 mesh runs, for example, the median per TG drops as follows once tracemalloc is off:

| Method | Inflated (traced) | Clean (no tracemalloc) |
|---|---|---|
| SOI | 23 ms | 3.8 ms |
| VAN | 84 ms | 12 ms |
| SPO | 172 ms | 44 ms |
| OCT-H | 4.9 s | 1.3 s |

The paper text (`cbg-benchmark-paper`, branch `draft-v4.0`, `sections/rq3-cost.tex` and `sections/rq4-selection.tex`) quotes the clean numbers. Two sets of paper figures still disagree with it.

- **Cost boxes** (`figs/cost_box.pooled.heap.pdf`, §6.1).
  - The Dec 1 paper build regenerated this figure from the traced default root, which put the inflated version into `outputs/paper/` and `outputs/analysis/v5/_cross/cost/`.
  - On 2026-12-04 the paper copy alone was fixed by hand, from a scratch rerun against `v2-notrace`. The repo outputs are still inflated.
- **Pareto panels** (`figs/pareto.cell.seen.pdf`, `pareto.cell.unseen.pdf`, `pareto.cell.seen.tf.pdf`, §6.2). All three use inflated runtimes. Two of them have no clean runs at all yet (see Context).

The cause is that every v5 command defaults to `--outputs-root outputs/benchmark/v2`, the traced runs (`scripts/analysis/v5/modules/paths.py:22`). The group configs never override it, and the `check-timing` preflight in `create_paper_artifacts.sh` reads the same default root. A traced run is therefore only flagged with a `TracedTimingWarning`, and the figure builds anyway.

## Context

**Runs per figure**

| Figure / panel | Group, role | Runs | Clean timings exist? |
|---|---|---|---|
| Cost boxes | pro-paper `seen` | pro-as0{1,2,3}-mesh | Yes, `outputs/benchmark/v2-notrace/` (2026-11-07) |
| Pareto: site census, label-covered | pro-paper `seen` | pro-as0{1,2,3}-mesh | Yes, same location |
| Pareto: site census, uncovered | pro-paper `unseen` | pro-as0{1,2,3}-loso | **No**, traced only (`v2/`, 2026-10-04) |
| Pareto: traffic observation | pro-tf `seen` | pro-as0{1,2,3}-weighted | **No**, traced, and these runs live on the TF machine |

**Commands and files**

- **Benchmark.** Run it with `snakemake -s scripts/benchmark/v2/Snakefile --configfile configs/<run>.yaml -j <N>`.
  - The output root comes from `bcfg("outputs_root", "outputs/benchmark/v2")`, which reads the config's `benchmark:` block first and then the top level. No `configs/pro-*.yaml` pins it, so `--config outputs_root=outputs/benchmark/v2-notrace` redirects a run.
  - In an empty root every combo runs anyway. `--forcerun run_combo` is needed only when re-timing in place.
- **Figures.**
  - Cost: `python -m scripts.analysis.v5.cli --group pro-paper plot-cost-box`.
  - Pareto: `python -m scripts.analysis.v5.cli --group pro-paper plot-pareto`, or `--group pro-tf`.
  - Prefix `PATH=$PWD/.venv/bin:$PATH` to both.
- **Group configs.** `configs/groups/pro-paper.yaml` and `configs/groups/pro-tf.yaml` hold the flags each command takes under `--group`.
  - A key must be one of the command's own flags. `outputs-root` is one for both commands.
  - `plot-pareto` takes a single `outputs_root` for `seen` and `unseen` together, so both run sets must live under the same root.
- **Full paper rebuild.** `scripts/analysis/v5/create_paper_artifacts.sh`. Its preflight runs `check-timing` on MESH+LOSO (around line 114), and `grun plot-cost-box` / `grun plot-pareto` sit around lines 226 and 233. `--copy-figs DIR` copies the paper PDFs into DIR.
- **Machine.** This machine has 16 cores. Part of the original inflation came from oversubscription (up to 20 jobs on 16 threads), so keep `-j` at or below the core count, and run one network at a time.

**Values the clean runs must reproduce** (pooled mesh, from a scratch rerun on 2026-12-04)

- **Median runtime per TG.** SOI 3.83 ms, VAN 12.0 ms, SPO 44.2 ms, OCT-H 1.26 s. OCT-H's p95 is 16.4 s, and its mean is 4.65 s.
- **Core-hours to geolocate 1M IPs.** SOI 1.30, VAN 3.97, SPO 13.5, OCT-H 1,292.
- **Peak heap.** OCT-H 24.05 MB; OCT-H with the geometric centroid instead (the overlay), 3.14 MB.
- **Accuracy is untouched.** Predictions are identical between `v2` and `v2-notrace`, so pareto accuracy (pooled cell accuracy) must stay as it is: SOI 50.1%, VAN 35.4%, OCT-H 73.6%, SPO 63.7%, S-P 49.1% (seen).

## Goals

1. Re-time the 3 LOSO runs without tracemalloc into `outputs/benchmark/v2-notrace/`, with predictions identical to `v2/`.
2. Make `plot-cost-box` and `plot-pareto` read `v2-notrace` under `--group pro-paper`, and make the paper script's `check-timing` check that same root, so a traced run fails loudly instead of building silently.
3. Regenerate the cost figure and the two pro-paper Pareto panels, refresh `outputs/paper/{pdf,json}`, and hand the PDFs to the paper repo.
4. For the TF panel, write down exactly what has to run on the TF machine (the pro-tf group). Do the config change here so the rerun only needs to drop in its outputs.
5. Report the new numbers the paper text depends on (see Approach, step 5).

## Approach

1. **LOSO re-time.** Run each network on its own:
   ```
   PATH=$PWD/.venv/bin:$PATH snakemake -s scripts/benchmark/v2/Snakefile \
       --configfile configs/pro-as0X-loso.yaml --config outputs_root=outputs/benchmark/v2-notrace -j 16
   ```
   Then compare each combo's predictions in `targets.parquet` against `outputs/benchmark/v2/pro-as0X-loso/`. Only the timing and heap columns may differ. Then run `check-timing --run-id ... --outputs-root outputs/benchmark/v2-notrace` on all 6 runs.
2. **Config.**
   - Add `outputs-root: outputs/benchmark/v2-notrace` under `plot-cost-box` and `plot-pareto` in `pro-paper.yaml`.
   - In `create_paper_artifacts.sh`, pass the same root to the preflight `check-timing`. Prefer a single variable over a second hard-coded path.
   - Check whether any other command that quotes runtimes reads the default root: `paper_stats.py`, `report-paper`, and any `plot-*` or `report-*` that touches `cost.per_target_cost`. Point those at the same root too.
3. **Rebuild.**
   - Run `plot-cost-box` and `plot-pareto` with `--group pro-paper`, then republish with `publish-paper-figs`, or run `create_paper_artifacts.sh` restricted to these sections if that is practical.
   - Copy `cost_box.pooled.heap.pdf`, `pareto.cell.seen.pdf` and `pareto.cell.unseen.pdf` into `../cbg-benchmark-paper/figs/`. Do not commit in the paper repo; the author commits there.
4. **TF.**
   - Add the same `outputs-root` line under `plot-pareto` in `pro-tf.yaml`, commented out until the clean runs exist.
   - Write the TF-machine recipe into report.md: the same snakemake call for `configs/pro-as0{1,2,3}-weighted.yaml` (the TF machine's committed configs), at `-j 16` (user decision, 2026-12-04). Nothing is copied back: TF data never leaves that machine, and its numbers come back by transcription (task `20261204-tf-paper-values-transcribe`).
   - Do not run anything on the TF machine yourself.
5. **Numbers for the paper.** Record these in report.md, each with its source file:
   - Each panel's median runtime per method, and its frontier membership.
   - The OCT-H/SPO runtime ratio, and any other pairwise ratio in `pareto.pairs.csv`.
   - OCT-H's median runtime on the uncovered panel (it was 2.3 s traced).
   - Cores for a daily 1M-IP refresh. 1,292 / 24 = 53.9, so the paper's "about 55" should become about 54.

## Caveats

- **Never overwrite or delete `outputs/benchmark/v2/`.** The traced runs are the reference for the prediction-identity check, and other analyses read them.
- **An empty `v2-notrace/pro-as0X-loso/` runs every combo.** That includes OCT-S (`octant_cbg_spl`) and the `*_geo` variants if the configs list them. That is fine, but it costs time. Do not edit the configs to drop combos. If wall time becomes a problem, report it rather than trimming.
- **LOSO has one fold per site,** and each fold re-fits its calibration, so expect it to take longer than the mesh re-time. Run AS-A first and extrapolate before starting the other two.
- **Check where the inputs live.** `inputs_root` defaults to `inputs/benchmark/v2`, but no `pro-*` folder is listed there; the configs may point elsewhere. Confirm the LOSO configs resolve their inputs before launching.
- **The frontier is expected to stay the same,** since every method was inflated by a similar factor and the runtime order is the same in both. That is an expectation, not a fact: report it if the frontier or a pick changes.
- **The TF panel stays inflated until the TF machine reruns.** Say so in report.md. Do not borrow mesh runtimes for it, because TF TGs are measured from fewer VPs, so their runtimes differ.
- **Commits:** none in either repo unless the user asks.
