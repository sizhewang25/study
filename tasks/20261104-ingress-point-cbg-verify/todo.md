# Verify the "ingress point explains CBG" §5 flow — Todo

## Phase 0: Setup & Discovery
- [x] Settle what SPO's MTL is: `spotter_cbg` = normal_dist LTD (pooled, band = mu +/- 1 sigma, clipped at 0 and 2/3 c) -> gaussian_density -> density_argmax. Region for this task = **SPO's 1σ region**: its stored bands through OCT's own MTL (`planar_annulus_weighted`, highest-weight-only); not a bound on the density's answer region (user, 2026-11-04)
- [x] Confirm the side labels: reuse the §4.2 has-X/no-X per TG (pooled `pro-paper.seen`) and map them onto the LOSO twins
- [x] Shared loader `scratchpad/ingress_cbg/load.py`: per-(run, fold, method, TG) frame + per-edge frame, cached parquet
- [x] Paired site-bootstrap helper (resample sites, keep replicas together)

## Phase 1: Claims on existing columns
- [x] 1: accuracy by side × method; OCT-H/OCT-S vs S-P on has-X with site-bootstrap CI
- [x] 1a: pooled min RTT by side (no-X/has-X median ratio, AUC); pooled Fig. 9 prototype
- [x] 1b: per-TG ρ(RTT, d) by side; min-RTT vs d scatter with 2/3 c line (has-X blue, no-X orange); edge share below 2/3 c (point scatter refuted; use per-TG rho / nearest-VP inflation)
- [x] 2a: participant-count shares 1 / 2 / ≥3 per method × side; stacked-bar prototype
- [x] 2c: VAN `none` rate by side; constraint tightness; leave-far-VP-out restores a region?
- [x] 2c follow-up: the 33% are planar-polygon exclusions; every FALLBACK has far (>10x), edge-tight excluders
- [ ] 2c: why VAN's far-VP upper bounds sit at d_true (bestline fit through site-mates? holds unseen too)
- [~] 3b lower-bound ablation: DROPPED (user, 2026-11-04). The VAN vs OCT difference is stated as linear (VAN low envelope) vs non-linear (OCT hull/spline) RTT-distance models, since real paths are not linear (detours, deployment)
- [x] 3b: VAN vs SOI LTD slope ratio per VP; VAN–SOI / VAN–S-P answer agreement on no-X
- [x] 4b: SPO LTD pooling check (shared μ/σ across VPs?)

## Phase 2: Replay + margin modules (plan: ~/.claude/plans/iterative-foraging-lollipop.md, approved 2026-11-04)
- [x] A0 timing probe: `spotter_1sigma` (all VPs, filter off) on 5 TGs -> s/TG, decide full vs site-stratified unseen
- [x] A1 `map_mtl.participants_of(row)` factored out (no behaviour change; map tests pass)
- [ ] A2 `modules/mtl_replay.py` + `report-mtl-replay`: variants VAN/SOI/OCT-H/OCT-S + `spotter_1sigma` (+ `--spo-filter on` sample); per-TG metrics (area/D², contains_tg, tg/pred-to-region /D, participants, excl true vs impl, excluder far ratio); cache per TG; seen + unseen
- [x] A3 replay gate: 100% match of recorded mtl_success / kind for VAN/SOI/OCT-H/OCT-S; every VAN FALLBACK empty
- [x] B1 `modules/cell_margin.py` + `report-cell-margin`: 24-bearing rays capped at D, bisection, start-outside flag; per-location **m̄ = mean_θ min{m(θ), D}** (primary; median as background) + per-(method, TG) error-direction margin; 1c boxplot of m̄/D; 72-bearing convergence check on a sample
- [x] B2 margin gate: correct <=> error < margin for every method (boundary tolerance)
- [~] C SPO checks (parked): answer cell in 1σ region; density rebuild from fit_checkpoint (argmax == recorded >= 99%) -> HDR50/90 vs 1σ region
- [ ] tests: `test_mtl_replay.py`, `test_cell_margin.py`; full v5 suite (only 3 known failures)

## Phase 2b: Claim verdicts (scratchpad scripts on module outputs)
- [x] 1c `c1c_margin.py`: boxplot of m̄/D + no-X/has-X ratio of median m̄, site-bootstrap CI (start-outside excluded)
- [x] 2b `c2b_tight_accurate.py`: area/D² box + inclusion bars, method × side
- [~] 2d `c2d_spo.py` (SPO parked by user 2026-11-04; SPO replay stopped, as01 cache kept): SPO has-X inclusion; error / margin misses vs hits
- [x] 3a `c3a_soi.py`: SOI no-X area vs others; answer-in-X's-cell % per method
- [x] 3c `c3c_oct_wrong.py`: OCT no-X wrong cases (inclusion, d_X-TG/D, seen vs unseen)
- [x] 3d `c3d_spo_tolerance.py`: SPO vs OCT-H no-X error_over_margin; error bearing vs X->TG
- [~] SPO `c_spo_checks.py` (parked): answer in 1σ region %; HDR comparison

## Pending decisions (user)
- [ ] Statistics: adopt "paired site bootstrap + site-level Wilcoxon/permutation robustness check" (see note, "Statistics: open decisions"); if yes, run Wilcoxon on every claim stated separable/tied, AS-A first
- [ ] Add the bootstrap citation sentence to the paper's methodology (verify bib entries)

## Phase 3: Case studies and wrap-up
- [ ] 4a: example VP hull vs spline annuli map; seen→unseen per method from `tab:seen-unseen`
- [ ] 4b: SPO density example map; tie to Figs. 11/12 numbers
- [ ] Verdict table (CONFIRMED / REFUTED / RESHAPED) in report.md; status line per claim in the note
- [ ] Confidentiality pass on report.md (%, ρ, ratios only; no counts)
- [ ] List which scripts to promote into v5 modules (follow-up task)
