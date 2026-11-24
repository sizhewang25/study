# Verify the "ingress point explains CBG" §5 flow — Plan

## Background

§4.2 now argues two things about S-P:
- S-P answers at the TG's ingress point X_in;
- S-P is correct only when the TG's cell holds X_in (has-X 93%, no-X 0%).

The user proposed extending that argument to the CBG methods as the §5 storyline. The proposal
has 12 claims (1a–4b), recorded in `notes/2026-11-04-ingress-point-cbg-flow.md`. Before any
prose is written, each claim must be confirmed, refuted or reshaped against the data. This task
does that.

## Context

- **Population.** `pro-paper` seen regime (`pro-as0{1,2,3}-mesh`, K-fold) with the 130-VP
  floor. The unseen regime is the `pro-as0{1,2,3}-loso` twins.
- **Methods.** `shortest_ping` = S-P, `million_scale_cbg` = SOI, `vanilla_cbg` = VAN,
  `octant_cbg_hull` = OCT-H, `octant_cbg_spl` = OCT-S, `spotter_cbg` = SPO.
- **Per-TG outcome.** `outputs/analysis/v5/<run>/classify/healpix-128/<combo>_tgs.parquet` has
  `cell_label`, `tg_seed_id`, `pred_seed_id`, `pred_dist_to_tg_km` and `site_id`.
- **Per-TG method internals.**
  `outputs/benchmark/v2/<run>/generic_csv/anchors_to_probes/fold_N/<combo>/targets.parquet` has
  these columns:
  - `mtl_participants`: per VP, `rtt_ms`, `echoed_upper_km`, `echoed_lower_km`, `vp_lat` and
    `vp_lon`;
  - `n_mtl_participants`;
  - `mtl_intersection_kind`: `polygon`, `none` or `vertex_list`;
  - `ltd_predictions`: every VP's annulus;
  - `n_obs`.
  - The `fit_checkpoint.pkl` file holds the fitted LTD models.
- **has-X / no-X labels.** These are the same side labels as §4.2, from
  `outputs/analysis/v5/_cross/pni-gap/pro-paper.seen/` (`sp_taxonomy_tgs.csv` /
  `sp_pni_cells_tgs.csv`, pooled), or from per-run `pni-gap/<pni>/sp_pni_cells_tgs.csv`.
- **Region reconstruction.** `scripts/analysis/v5/modules/map_mtl.py` has `_region_task`,
  `argmax_grid_regions`, `is_density_mtl` and the region cache. Reuse it rather than
  re-deriving the MTL geometry.
- **Raw edges** (VP–TG RTT and distance): `edges.py` / `sp_pni_cells.load_runs`. **Cells:**
  `cells.py` and `seeds.py`.
- **Existing figures the flow cites:**
  - Fig. 9 `figure_x_cell_rtt`;
  - Fig. 11 `figure_exclusive_error` (SPO vs OCT-H);
  - Fig. 12 `spo_vs_octh_replica_spread_error`;
  - `tab:x-cell` and `tab:seen-unseen` (the s5 reader).

## Goals

For each claim:
- a verdict (CONFIRMED, REFUTED or RESHAPED);
- the operational definition used;
- the numbers, as %, ρ or ratios only;
- the site-bootstrap CI for any between-method or between-side comparison.

All results are collected in `report.md`. Each claim maps to one scratchpad script, so that
the ones that survive can later be promoted into v5 modules.

| Claim | Operational test |
|---|---|
| 1 | accuracy by side per method (`tab:x-cell`), plus a paired site bootstrap for OCT-H vs S-P on has-X |
| 1a | pooled min RTT by side: the no-X / has-X median ratio and the AUC |
| 1b | per-TG Spearman ρ(RTT, d(VP,TG)) by side, plus the point scatter of min RTT vs nearest-VP / min-RTT-VP distance with the 2/3 c line; share of edges below 2/3 c by side |
| 1c | room around the TG by side: per-location median of 24 ray-cast margins (capped at D), as margin / D; boxplot + median ratio (see Decisions) |
| 2a | `n_mtl_participants` share in 1 / 2 / ≥3 per method × side |
| 2b | intersection area (polygon area; for density methods the region used for the answer) per method × side; truth-inclusion rate per method × side |
| 2c | VAN: `none` rate by side; whether removing far / most-constraining VPs restores a non-empty region; constraint tightness (upper-bound / true distance ratio) |
| 2d | SPO: truth-inclusion rate on has-X; error / cell-radius for SPO's has-X misses vs hits |
| 3a | SOI no-X: intersection area vs other methods; answer in X's cell share (as for S-P's 85%) |
| 3b | VAN vs SOI: per-VP LTD slope ratio; VAN–SOI and VAN–S-P agreement on no-X; whether the indirect-routing edges drive VAN's fit |
| 3c | OCT-H / OCT-S no-X: area and inclusion; wrong-case features (truth inclusion, site seen in training, distance to X) |
| 3d | SPO no-X: correct-rate vs cell size; error direction (angle between pred−X and TG−X) |
| 4a | OCT-H vs OCT-S: an example VP with hull vs spline annuli; seen→unseen drop per method (already in `tab:seen-unseen`) |
| 4b | SPO: LTD pooling (are μ/σ shared across VPs?); replica error spread vs OCT-H (Fig. 12); exclusive-error CDF (Fig. 11) |

## Approach

1. **Shared loader** (`scratchpad/ingress_cbg/load.py`). It builds one tidy per-(run, fold,
   method, TG) frame with these columns:
   - side, site, cell_label, error, solved;
   - n participants, intersection kind;
   - region area, truth inclusion.

   It also builds a per-edge frame (VP, TG, RTT, d) with side labels. Both are cached as
   parquet in the scratchpad.
2. **One script per claim group** (`c1_*.py`, `c2_*.py`, …). Each prints a small table and
   writes a JSON next to it, and the claim group's figure prototypes go to PNGs in the
   scratchpad.
3. **Comparisons** use a paired site bootstrap, which resamples sites and keeps the replicas
   together.
4. **Each verdict** goes into `report.md` as soon as its script runs. The note gets a short
   status line per claim.
5. **Ordering.** Claims that need only existing columns come first (1, 1a, 1b, 2a, 2c-rate,
   3b-slope, 4b-pooling). Region reconstruction comes next (2b, 2d, 3a, 3c), then the case
   studies (3d, 4a, 4b figures).

## Decisions (2026-11-04)

- **SPO's 1σ region.**
  - SPO's stored per-VP bands are μ ± 1σ.
  - The region is those bands run through OCT's own MTL (`planar_annulus_weighted`, highest
    weight only), so it is never empty and the comparison with OCT isolates the LTD.
  - It is not a bound on the density's answer region. Cross-check it against the answer cell
    and against the highest-density cells.
- **Area is reported as area / D²** (footprint span, as in the d/D error normalisation). No
  bounded cells in the paper.
- **The replay is a v5 module** (`mtl_replay.py`, `report-mtl-replay`), not scratchpad code.
- **The 3b ablation is dropped.** VAN vs OCT is explained as a linear vs a non-linear
  RTT–distance model.
- **OCT's MTL** (`planar_annulus_weighted`, `inv_power` k=2, `highest_weight_only`) returns the
  single face with the highest total weight. Each ring weighs 1/RTT², so the low-RTT rings
  dominate. It is not "the area covered by the most rings".
- **Circle filter.**
  - OCT-H and OCT-S run the same engulfing-disk filter as SOI and VAN (`enable_circle_filter`).
    For rings it also drops the engulfing VP's inner bound, which is why OCT's participants are
    about 13–25% of the VPs.
  - SPO's density uses every VP, so SPO's 1σ region is replayed with the filter **off**. Filter
    on is run on a sample, as a sensitivity check.
- **Cell size via ray casting** (1c / 3d): the distance from the TG to its cell boundary along
  a great-circle direction, as margin / D, capped at D with peripheral rays flagged "open".
  Great-circle Voronoi cells are convex, so along the TG→prediction direction,
  correct ⇔ error < margin.
- **Direction-averaged margin (user, 2026-11-04; supersedes the per-location median).**

  For a TG at t in cell C, let m(θ) be the great-circle distance from t to C's boundary along
  the great circle leaving t at initial bearing θ, capped at D. Then

  m̄ = E_θ~U[0,2π) [min{m(θ), D}] ≈ (1/24) Σ_k min{m(15°·k), D}

  m̄ is the expected distance an answer can stray from the TG in a random direction before it
  leaves the TG's cell. Because m̄ = ∫₀^D P_θ(m(θ) > e) de, m̄/D is the probability that an
  error of uniformly random size in [0, D], in a uniformly random direction, stays in the cell.
  - The cap is lossless, because errors are bounded by D.
  - m = 0 for TGs whose own location's nearest seed is not their seed. These are flagged and
    excluded from the box.
  - m̄ describes the cell, not a method. Per-method error directions are claim 3d.
  - Check: 72 bearings give the same m̄ within tolerance on a sample.
  - Background only: the median, the closed-only gap, the TG-weighted version.
- **1c presentation:**
  - a boxplot of the per-location m̄ / D by side, with a cap line at 1 and the
    share of locations at the cap;
  - plus the no-X / has-X ratio of median m̄ with its site-bootstrap CI.

  The median-over-rays, closed-only and TG-weighted versions are background checks only.

## Caveats

- **Figure meaning of SPO's intersection is open.**
  - The runs report `vertex_list` with all VPs participating.
  - An older finding says spotter_* uses Octant hard geometry with a MAP centre.
  - Settle which MTL SPO runs before defining SPO's area and inclusion (2b, 2d, 3d, 4b).
- **Unbounded cells.** Peripheral cells have unbounded area, so a naive cell area would make
  (1c) trivially true at the edge. Superseded: ray casting capped at D, with the share of locations at the cap shown.
- **Separability.**
  - OCT vs S-P on has-X (95 vs 93) is likely inside noise, given an effective n of about 66–99
    sites.
  - Report the CI before writing "exceeds".
- **Memorisation confound.** Seen-regime no-X wins for OCT-H mix geometry with label
  memorisation. Where it matters, report both regimes (3c, 4a).
- **VAN's unanswered TGs.** A `none` intersection has no area and no inclusion. Keep these TGs
  in the denominators and report them as their own bar.
- **Confidentiality.**
  - The scratchpad may hold raw km/ms for checking.
  - Anything copied to `report.md` or the paper is %, ρ or a ratio, with no absolute counts.
- **No repo code changes in this task.** Promotion into v5 modules is a follow-up task, once
  the claims are settled.
