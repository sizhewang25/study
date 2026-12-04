# Traffic-observation numbers from the TF machine, transcribed by hand: Plan

> **Revised 2026-12-04 (author): no paper slugs for now.** The TF machine runs
> `scripts/analysis/v5/run_tf.sh`, which re-times the TF runs, builds the artifacts and ends
> with `scripts/analysis/v5/tf_export.py`. That exporter writes
> `outputs/analysis/v5/_cross/paper/pro-tf/tf_export.{json,txt}` and prints the sheet. The
> author reads the sheet off the screen. Phases 1–3 below (slugs, sheet.py, show.py) are on hold.

## Background

Paper §5.6 (`sec:rq1-all`, cbg-benchmark-paper `sections/rq1_2-accuracy.tex`) now has Table 3 (`tab:rq1-all`): the region attribution accuracy of the five methods in three settings.

- **Site census at label-covered and at uncovered sites (mesh and LOSO runs).** These numbers are on this machine. On 2026-12-04 they were checked against `outputs/analysis/v5/_cross/loso-delta/pro-paper/loso_delta{,.by_has_x}.csv`.
- **Traffic observation at label-covered sites (TF runs `pro-as0{1,2,3}-weighted`).** These numbers exist only on the TF machine. The paper's only record is `notes/2026-11-03-tf-single-vp-findings.md`: OCT 90, SOI 90, S-P 89, VAN 83 (6% unanswered), SPO 81, has-X share 89%, 11% of TGs with one VP. The paper took them from that note through nov16 §8 and App. D. Nobody on this machine can re-check them, and the author does not know where to read them.

## Context

- **The collector already exists.**
  - `python -m scripts.analysis.v5.paper_values.generate --group pro-tf` evaluates every slug registered for the group. The TF slugs are in `scripts/analysis/v5/paper_values/tf.py`.
  - It writes `outputs/paper/values/pro-tf.json` with `{value, latex, fmt, section, source, status}` per slug, plus `created_utc` and the `git` state.
  - The mesh twin is `pro-paper.json`, last built 2026-11-16, with 194 slugs and 51 claims.
  - `paper_values/render.py` already takes `--values pro-paper.json --values pro-tf.json`, and `derived.py` holds the cross-group slugs.
- **Why it does not reach the paper today:**
  1. `scripts/analysis/v5/create_tf_artifacts.sh` never calls `paper_values.generate`. Its "data report" step runs the older one-off `paper_stats.py --group pro-tf`.
  2. `outputs/` is gitignored (`.gitignore:209`), so `pro-tf.json` never leaves the TF machine.
  3. `tf.py` lacks most of what §5.6 needs:
     - It has `tf.acc.<m>`, `tf.unans.van`, `tf.x.share.has-x`, `tf.vps.one/two` and `tf.err.p50.<m>`.
     - It has no has-X / no-X accuracy per method, no unanswered share per method and no per-network accuracy.
     - Its section tags are the old ones ("App. E", "§8", "§1").
- **Inputs on the TF machine:**
  - Pooled outcome bars: `_cross/classify/<pro-tf>/outcome_bars.unbounded.pooled.healpix-128.csv`.
  - Per-TG labels: `<run>/classify/healpix-128/<combo>_tgs.parquet`.
  - The has-X flag: `attach_has_x` in `modules/loso_delta.py`, which reads `<run>/pni-gap/*/sp_pni_cells_tgs.csv`. `create_tf_artifacts.sh` builds it through `plot-pni-gap` and `report-sp-pni-cells`.
  - Pareto: `_cross/pareto/<pro-tf>/pareto.csv`, with `acc_min` and `acc_max` per method.
- **Mesh-side pattern to mirror:** `paper_values/mesh.py`, which defines `x.acc.<side>.<m>` (lines 153–164) and `x.acc.unseen.<side>.<m>` (line 393).
- **Method keys:** `s-p`, `soi`, `van`, `oct-h`, `spo`. OCT-S is out of the paper since 2026-12-03, but the code keeps it. The paper draws OCT-H as "OCT".

## Goals

1. **One command on the TF machine** produces a values file that covers every traffic-observation number in §5.6 and Table 3.
   - It must include the decimals that order OCT and SOI, which are both 90%.
2. **The same command prints a short "transcription sheet"** on the TF machine's screen. It holds only the numbers §5.6 quotes, each rounded the way the paper writes it, plus a provenance stamp: the run IDs, the git commit and the time. The author reads it there and types the numbers in by hand.
3. **The transcribed numbers have one tracked home on this machine,** `scripts/analysis/v5/paper_values/transcribed/pro-tf.yaml`. Each number records the stamp of the sheet it came from. One command prints Table 3 from that file plus the mesh values file, so nobody hunts for numbers again.
4. **The sheet holds aggregates only:** percentages, percentage points, ratios and normalized medians. No TG IDs, IPs, coordinates or TG/site counts. It stays short enough to copy without errors, roughly 40 numbers.

## Approach

1. **Slugs (`paper_values/tf.py`):** add §5.6 slugs and re-tag the TF entries the paper still uses with `section="§5.6"`. New slugs:
   - `tf.x.acc.{has-x,no-x}.<m>`: per-TG labels from `<combo>_tgs.parquet` joined with `attach_has_x`, pooled over the three runs. Reuse the cached `_tgs` frame pattern.
   - `tf.unans.<m>` for every method, not only VAN.
   - `tf.acc.{as-a,as-b,as-c}.<m>`: per-network accuracy, keyed by each config's `dataset_label` (AS-A/B/C, never AS-1/2/3), or `acc_min`/`acc_max` from `pareto.csv`.
   - A claim, `claim.tf.order-oct-soi`, that records which of OCT and SOI is ahead, unrounded.
2. **Mesh side (`paper_values/mesh.py`):** check that the Table 3 mesh and LOSO numbers are registered (`acc.seen.<m>`, `acc.unseen.<m>`, `loso.drop.<m>`, `x.share.has-x`, `x.acc.unseen.*`). Add only what is missing, such as the VAN has-X unanswered share at covered vs. uncovered sites (41 → 78%).
3. **Transcription sheet (TF machine, prints only):** `python -m scripts.analysis.v5.paper_values.sheet --group pro-tf --section §5.6`.
   - Reads the `pro-tf.json` that `generate` wrote locally; the full file stays on the TF machine.
   - Prints one line per slug: `key  value-as-the-paper-writes-it  (unrounded)`.
   - Prints a stamp line: run IDs, git short hash and `created_utc`.
   - Refuses any slug whose fmt is `int` and whose key names TGs or sites. Allowlist the few safe ints, such as `tf.nox.max-vps`.
   - Lay the lines out in Table 3's order, so they can be typed straight across.
4. **Wire the script:** `create_tf_artifacts.sh` runs `paper_values.generate --group pro-tf`, then `sheet`, as its data-report step, and tells the author to transcribe the sheet.
   - Keep the `paper_stats` call until the new slugs cover everything it printed, then drop it.
5. **Transcribed file (this machine, tracked):** `scripts/analysis/v5/paper_values/transcribed/pro-tf.yaml`.
   - Layout: `stamp: {runs, commit, created_utc, transcribed_on}` plus `slugs: {key: value}`.
   - A loader turns it into the same shape as a `generate` output, so `render.py --values` and `derived.py` take it unchanged.
   - Validation: every key must exist in `tf.py`, every value must parse in its fmt, and slugs that `tf.py` has but the file lacks are listed as missing.
6. **Printer (this machine, `paper_values/show.py`):**
   - `python -m scripts.analysis.v5.paper_values.show --table rq1-all` prints Table 3 as text, and as the LaTeX `tabular` body. Mesh and LOSO cells come from `outputs/paper/values/pro-paper.json`, traffic cells from `transcribed/pro-tf.yaml`.
   - `--section §5.6` lists every slug of a section with its value and where it came from: the mesh `source`, or the transcription stamp.
   - It flags a transcription whose commit is older than the slug definitions in `tf.py`, a missing slug, and traced runtimes.
7. **Recipe** (written into report.md):
   1. On the TF machine: `git pull`, run `create_tf_artifacts.sh`, and read the sheet on screen.
   2. On this machine: type the sheet into `transcribed/pro-tf.yaml`, run `show --check pro-tf` to validate it, then `show --table rq1-all`.
   - Code moves to the TF machine through `git pull`. No file moves back.

## Caveats

- **No file leaves the TF machine (author, 2026-12-04).** That rules out git push, scp and copying the values file. The only way back is the author reading the sheet and typing the aggregate numbers in by hand. Keep the sheet short, and validate what was typed (step 5).
- **Transcription errors** are the new risk. `show --check` catches unknown keys and badly formatted values, but not a wrong digit. Recheck the Table 3 cells against the screen once.
- **Privacy.** The sheet must stay aggregate-only. Check every new slug's fmt before it is printed.
- **TF runtimes are still traced.** The TF runs predate 2026-11-07, so their runtimes are inflated (see task `20261204-notrace-cost-pareto-figs`). Accuracy is unaffected. `show` must mark `tf.pareto.rt.*` as traced until the TF re-time lands.
- **SPO's TF accuracy depends on the single-VP rule** (commit `15c65c1`, memory `project_spo_single_vp_rule`). The TF runs must include that rule. If a fresh run gives SPO ≠ 81%, that is why.
- **The mesh snapshot is from 2026-11-16.** Regenerate it before trusting it next to a fresh TF file.
- **Nothing here commits to the paper repo.** The author edits Table 3 from `show`'s output.
- **No commits in cbg-framework without the author's go-ahead.** Nothing is ever committed from the TF machine.
