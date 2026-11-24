# Verify the "ingress point explains CBG" §5 flow — Report

**Status**: In Progress (Phase 1 done; Phases 2–3 pending)
**Created**: 2026-11-04
**Last Updated**: 2026-11-04

## Summary

This task checks the user's proposed §5 flow (`notes/2026-11-04-ingress-point-cbg-flow.md`).
The code is in
`/tmp/claude-1000/-home-nuwinslab-workspace-atnt-cbg-framework/4fd91262-b79c-4dcc-9ee3-9861b9ddb064/scratchpad/ingress_cbg/`:
- `load.py`: caches and the site bootstrap;
- `c1_accuracy_by_side.py`;
- `c1ab_rtt_routing.py`;
- `c2a_participants.py`;
- `c_internals.py`.

Each script writes a JSON next to it. The population is `pro-paper` seen (unseen = the LOSO
twins), with the 130-VP floor, and all TGs are scored. The has-X share of TGs is 53%.

## Findings

| Claim | Verdict | Evidence (seen unless stated) |
|---|---|---|
| 1 has-X ≫ no-X | **CONFIRMED** | every CBG method's has-X accuracy is above its no-X accuracy (table below) |
| 1 "OCT exceeds S-P on has-X" | **RESHAPED → ties** | OCT-H − S-P +1.5 pp [−5.4, +9.6]; OCT-S the same; SPO −9.0 pp [−24, +6] n.s. Only VAN is separably below (−40 pp) |
| 1 "OCT-H leads no-X; OCT-S/SPO second tier" | **RESHAPED → one tier** | OCT-H − OCT-S +9.3 pp [−4, +22]; OCT-H − SPO +9.2 [−14, +31]; OCT-S − SPO −0.2. All three are tied and all separably above VAN / SOI |
| 1a smaller min RTT on has-X | **CONFIRMED** | pooled no-X / has-X median min RTT = 6.8× [5.4, 10.0]; AUC 0.95; per network 9.3× / 9.1× / 5.4× |
| 1b less indirect routing on has-X | **CONFIRMED, reshaped test** | the nearest VP is about as close (no-X / has-X distance 1.14×), but its RTT inflation over the 2/3 c floor is 6.3× larger on no-X. Per-TG ρ(RTT, d): median 0.95 vs 0.86, p10 0.89 vs 0.42 |
| 1b as a point scatter (min RTT vs d) | **DROPPED (user, 2026-11-04)**; has-X nearby VPs are near-ties | across TGs, ρ(min RTT, d_nearest) = −0.47 has-X / +0.35 no-X; ρ(min RTT, d of the S-P VP) = 0.18 / 0.92. The per-TG scatter does not show "has-X has the stronger ρ", so use the per-TG ρ distribution or the nearest-VP inflation instead |
| 1c no-X cells larger | **REFUTED** | direction-averaged margin m̄/D by location (`report-cell-margin`): median 0.138 has-X vs 0.100 no-X. no-X / has-X = 0.72 [0.41, 1.11] (site bootstrap), n.s. and leaning smaller. Closed-only 0.98 [0.66, 1.38]. No location's m̄ reaches the cap (open directions: 8% / 4% on average). 5° steps change m̄ by a median of 0.001 D, so 24 bearings suffice |
| 2a SOI ≈ S-P via a single VP | **CONFIRMED on has-X** | SOI 1-VP share: has-X 63%, no-X 30% (≥3 VPs: 12% / 34%). VAN / OCT-H / OCT-S are ≥3 VPs in ≥97%. SPO uses every measuring VP (100%) |
| 2b OCT tight + accurate | pending (Phase 2) | per-VP hint: OCT-H annuli exclude the TG for 6% / 4% of (TG, VP) pairs (has-X / no-X); OCT-S 8% / 14% |
| 2c VAN fails by disagreeing tight constraints from distributed VPs | **PARTLY, reshape** | VAN's unanswered TGs are **all has-X** (41% of has-X, 0% of no-X). Of those, 67% have ≥1 participant whose disk excludes the TG; the excluding VPs are far (median 68× the nearest-VP distance) but only marginally tight (upper / d_true median 1.00). **33% have no excluding participant at all**, so their empty intersection is not a constraint disagreement. Check the polygon resolution for tiny disks |
| 2d SPO tight but excludes the TG | **SUPPORTED (per VP)** | SPO's annuli exclude the TG for 31% / 29% of (TG, VP) pairs, against ≤14% for OCT-S, 6% for OCT-H and ≤1% for VAN. Region-level inclusion is pending (Phase 2) |
| 3a SOI coarse intersection | pending (Phase 2) | no-X answer cell == S-P's for 90% of TGs; SOI's annulus width / d_true = 2.25 (widest) |
| 3b VAN skewed toward 2/3 c | **REFUTED as stated, reshape** | VAN's upper bound is 0.66× SOI's 2/3 c bound (median; OCT/SPO 0.61–0.64), so its slope is close to the learned LTDs, not to 2/3 c. What VAN shares with SOI is **no lower bound** (annulus width / d_true 1.2–1.5 vs 0.5–0.7 for OCT/SPO). On no-X, VAN's answer cell == SOI's for 62% and == S-P's for 56% (SOI == S-P 90%, OCT-H == S-P 25%, SPO == S-P 32%) |
| 3c OCT no-X wrong cases | pending (Phase 2) | |
| 3d SPO error tolerated by big no-X cells | **RESHAPED: direction, not size** | no-X cells are not larger (1c). SPO's no-X errors point where the cell has more room: the margin along the error direction is 1.39× OCT-H's [1.01, 1.74] seen, 1.47× [1.11, 2.05] unseen, and 1.41× S-P's [1.08, 2.11]. Relative to the TG's own m̄, every method errs toward the nearer boundary (margin_err_dir / m̄ p50: SPO 0.82, OCT-S 0.72, OCT-H 0.62, S-P 0.52, SOI 0.49, VAN 0.49), and SPO least. error / margin, SPO / OCT-H = 1.35 [0.66, 2.75], n.s. |
| 4a hull memorises, spline generalises | **SUPPORTED (aggregate)** | unseen − seen: OCT-H has-X −4.2 / no-X −28.5 pp; OCT-S −1.7 / −17.0; SPO −2.7 / −1.0. The case-study figure is pending |
| 4b SPO pooled smoothing | **CONFIRMED (mechanism)** | within a fold, RTT alone explains R² = 0.994 of log upper and 0.980 of log lower for SPO (a single curve for every VP); OCT-H 0.938 / 0.635, OCT-S 0.931 / 0.772. Figs. 11/12 numbers pending |

Accuracy (%) by side (`c1.json`); this reproduces `tab:x-cell`:

| | S-P | SOI | VAN | OCT-H | OCT-S | SPO |
|---|---|---|---|---|---|---|
| has-X seen | 93.3 | 93.3 | 53.1 (41.2 unanswered) | 94.8 | 94.8 | 84.3 |
| no-X seen | 0.0 | 2.2 | 15.7 | 50.0 | 40.7 | 40.8 |
| has-X unseen | 93.3 | 93.3 | 16.8 (77.5 unanswered) | 90.6 | 93.1 | 81.6 |
| no-X unseen | 0.0 | 2.2 | 15.7 | 21.5 | 23.7 | 39.8 |

## Follow-ups (2026-11-04, after user review)

**1b proof** (`c1b_proof.py`). Measure 1 is per-TG ρ(RTT, d(VP,TG)):
- median 0.95 vs 0.86;
- the share of TGs with ρ < 0.8 is 3.7% vs 25.8%, a gap of +22 pp [7, 38];
- the median difference is 0.09 [0.02, 0.11].

Measure 2 was first a nearest-VP inflation ratio (6.3×). That is **not site-robust**: its
interval is [0.8, 14], because nearest-VP distance is a property of the site. Its ρ with the
detour also shares 1/d_near, so it is inflated. The replacement:
- On no-X, the nearest VP's RTT tracks the path through X: ρ(RTT_near, d_near + d_X-TG) = 0.67,
  against 0.30 for ρ(RTT_near, d_near). The gap of +0.36 [0.03, 0.71] is separable.
- On has-X, it tracks neither (0.07 / −0.24), because the nearby VPs are near-ties.
- 0% of nearest VPs measure an RTT below the 2/3 c floor of the path through X.

**2c VAN** (`c2c_van_planar.py`, replaying `planar_circle`'s 64-gon disks). **Every**
unanswered TG has a participant that excludes it:
- 67% are excluded by the great-circle disk;
- 33% only by the planar polygon, because of the flat lat/lon distortion of large disks.

The excluding VPs are:
- far: a median of 106× the nearest-VP distance, and 96% are more than 10× farther than the
  nearest VP;
- tight: upper / d_true has p10–p90 of 0.998–1.007, so the disk edge passes through the TG;
- about 5 per TG (median);
- almost never nearby: 0.7% are within 2× the nearest-VP distance.

This supports the user's hypothesis that tight disks from far-away VPs cut out the true
region. Unanswered TGs rise further unseen (77.5% of has-X), so the tightness is not
memorisation. **Open:** why VAN's far-VP upper bounds sit at d_true.

**Region geometry is not stored.** `targets.parquet` keeps the participants (with bounds and
coordinates), `mtl_intersection_kind`, the participant count and the point. Area and
inclusion need a replay of the run's own MTL (`map_mtl._region_task`). Approximating with
great-circle disks would misjudge VAN for 33% of its failures.

## Phase 2 modules (2026-11-04)

- **`report-cell-margin` (`modules/cell_margin.py`).**
  - Gates: correct ⇔ error < margin for **100%** of answers, for all six methods, seen and
    unseen. Start-outside TGs are 0%.
  - Figure: `_cross/cell-margin/pro-paper/cell_margin_box.png`.
- **`report-mtl-replay` (`modules/mtl_replay.py`).**
  - The sample gate gives a 100% replay match (VAN / SOI / OCT-H).
  - Full run in progress. SPO's 1σ region takes about 58 s per TG with all VPs, so the plan is
    seen in full, unseen on a 20% site sample, and filter-on on a 10% sample.
  - **Early hint for 2b.** OCT-H's top-weighted face is tiny (about 10⁻⁷ D² on a sample) and
    did not contain the TG on 4/4 sample TGs, even when the answer was correct. "Inclusion"
    may be too strict as the 2b measure, so weigh TG-to-region / D alongside it.

## Direction of no-X errors (2026-11-04, `c3d_toward_x.py`, `c4b_by_network.py`)

**Linear models err toward X.**
- The median angle between the error and TG→X is S-P 2°, SOI 3°, VAN 23°.
- 69–76% of their errors point within 45° of X.
- They are 0–14% correct when pointing toward X.
- This is the 3a/3b mechanism: they answer toward the ingress point.

**Non-linear models leave X's direction.**
- Median angle: OCT-H 64°, OCT-S 67°, SPO 69°. Only 19–37% point toward X.
- Accuracy is about 2× higher when pointing away from X.

**SPO vs OCT-H.**
- Toward-X share: +11 pp [−10, 33], n.s.
- Among away-from-X errors, SPO still has more relative room (0.84 vs 0.62 seen).
- So SPO's 1.4× margin is not "avoids X". The hypothesis is a pull toward the density-weighted
  VP centroid; test it with the density check.

**Per network: the claim "SPO > OCT-H in AS-A" holds only on unseen sites.**

| AS-A, SPO − OCT-H | seen | unseen |
|---|---|---|
| all TGs | +6.3 pp [−6.5, 23.2], n.s. | +15.1 [1.7, 32.1], **separable** |
| no-X | +9.0 [−33, 60] | +22.0 [1.0, 49.0], **separable** |

- The no-X subset is only 25% of AS-A TGs, at 25% of its sites.
- The direction metric (margin along error / m̄, no-X) is SPO > OCT-H in **every** network:
  - AS-A 0.82 vs 0.44 (the largest gap);
  - AS-B 0.84 vs 0.75;
  - AS-C 0.73 vs 0.60.

## no-X answers relative to X_in (= S-P's answer) and the TG (2026-11-04, `c3_xin_vs_tg.py`)

Medians over no-X TGs:

| | SOI | VAN | OCT-H | OCT-S | SPO |
|---|---|---|---|---|---|
| angle at TG, answer vs X_in (seen) | 0.6° | 16° | 59° | 63° | 50° |
| moved off X_in / d(X_in, TG) (seen) | 0.03 | 0.45 | 0.98 | 1.03 | 0.98 |
| gap closed, 1 − d(ans, TG)/d(X_in, TG) (seen) | 0.02 | 0.36 | 0.47 | 0.27 | −0.05 |
| angle at X_in, answer vs TG (seen) | 34° | 27° | 24° | 39° | 59° |
| gap closed (unseen) | 0.02 | 0.36 | 0.04 | −0.03 | −0.11 |
| angle at X_in (unseen) | 34° | 27° | 48° | 66° | 59° |

What the table shows, by method:
- **SOI** sits on X_in.
- **VAN** moves partway toward the TG.
- **OCT-H and OCT-S** move toward the TG on seen sites only. Unseen, they still move off X_in
  by the full gap, but not toward the TG, which fits memorisation.
- **SPO** moves off X_in by the full gap, sideways: it is no closer to the TG than X_in is,
  yet it is 40% correct, because the answer lands in a direction with room.

**VAN's 16% no-X wins**, wins vs losses:
- gap closed 0.57 vs 0.25;
- moved off X_in 0.72 vs 0.44;
- error / margin 0.77 vs 1.70.

VAN wins exactly where its pull off X_in is strong enough to re-enter the TG's cell.

## Seen-only directionality with CIs (2026-11-04, `c3_seen_ci.py`)

The user's decision: the no-X observation section uses seen sites only, and unseen sites wait
for the OCT case study. Medians over no-X TGs, site-bootstrap 95% CIs:

| no-X, seen | SOI | VAN | OCT-H | OCT-S | SPO |
|---|---|---|---|---|---|
| step: moved off X_in / gap | 0.03 [0.00, 0.13] | 0.45 [0.42, 0.50] | 0.98 [0.87, 1.01] | 1.03 [0.99, 1.09] | 0.98 [0.77, 1.26] |
| heading: angle at X_in to TG | 34° [22, 43] | 27° [17, 51] | 24° [14, 47] | 39° [22, 60] | 59° [45, 66] |
| gap closed | 0.02 [0.00, 0.11] | 0.36 [0.13, 0.45] | 0.47 [0.18, 0.63] | 0.27 [−0.05, 0.47] | −0.05 [−0.25, 0.16] |

**Separable:**
- VAN − SOI gap closed: +0.34 [0.13, 0.43].
- OCT-H − VAN step: +0.53 [0.42, 0.57].
- OCT-H − SPO gap closed: +0.52 [0.29, 0.76].
- OCT-H − SPO heading: −35° [−46, −11].
- OCT-H − OCT-S gap closed: +0.20 [0.05, 0.51].

**Not separable:**
- OCT-H vs VAN, heading and gap closed;
- OCT-S vs SPO, gap closed (borderline).

## Region claims, geometric methods, seen sites (2026-11-04, `c_regions.py`; SPO left empty by the user)

**Full replay gate.** The replay matches the recorded outcome and kind for 100% of TGs, for
VAN, SOI, OCT-H and OCT-S, on seen and unseen sites.

Medians; areas over D², distances over D.

| seen | SOI has-X | SOI no-X | VAN has-X | VAN no-X | OCT-H has-X | OCT-H no-X | OCT-S has-X | OCT-S no-X |
|---|---|---|---|---|---|---|---|---|
| empty region | 0% | 0% | 41.2% | 0% | 0% | 0% | 0% | 0% |
| area / D² (answered) | 3.3e-3 | 0.17 | 2.2e-4 | 4.2e-2 | 1.4e-7 | 7.2e-4 | 1.6e-7 | 1.7e-4 |
| TG inside region (answered) | 100% | 100% | 44.9% | 88.5% | 3.1% | 11.5% | 2.4% | 6.3% |
| TG-to-region / D (answered) | 0 | 0 | 4.9e-4 | 0 | 3.2e-4 | 1.7e-2 | 5.4e-4 | 6.4e-2 |
| correct if TG inside / outside | 93 / – | 2 / – | 97 / 85 | 18 / 0 | 100 / 95 | 99 / 44 | 100 / 95 | 100 / 37 |

Paired site bootstrap, area ratios of medians:

| ratio | has-X | no-X |
|---|---|---|
| OCT-H / SOI | 4e-5 | 0.004 [0.002, 0.012] |
| OCT-H / VAN | 6e-4 [3e-4, 2e-3] | 0.017 [0.006, 0.057] |
| VAN / SOI | 0.068 [0.025, 0.14] | 0.25 [0.18, 0.35] |
| OCT-H / OCT-S | 0.88 [0.59, 1.54], n.s. | 4.3 [1.7, 9.8] |

The TG-to-region ratios against SOI and VAN are undefined, because their medians are 0. Use
inclusion there instead.

**Verdicts:**
- **2b RESHAPED.**
  - "Tight" is confirmed: OCT's regions are 3–4 orders of magnitude smaller than VAN's and about
    4.5 smaller than SOI's on has-X.
  - "Accurate positioning = the region contains the TG" is **refuted**. OCT's single
    top-weighted face holds the TG for only 3% (OCT-H) / 2% (OCT-S) of has-X TGs, and the median
    has-X TG has 40–47% of OCT's kept rings excluding it.
  - OCT is still 95% correct, because the face lies right next to the TG (3e-4 D median).
  - The right word is "close", not "containing".
- **3a CONFIRMED.**
  - SOI's region always holds the TG (its 2/3 c disks never exclude it) but is coarse: 17% of D²
    on no-X, 52× its has-X area.
  - Its answer still sits at X_in (step 0.03).
- **VAN no-X.**
  - Its region holds the TG for 88.5% of TGs, yet it is only 16% correct.
  - The region is large (4% of D², a quarter of SOI's), and its centroid is pulled toward X_in
    (step 0.45).
  - So VAN's no-X losses are a CTR-on-a-coarse-region effect, not exclusion.
- **3c CHARACTERISED.** OCT fails on no-X when its full step heads the wrong way, not when it
  stays at X_in.

  | | step | heading | gap closed |
  |---|---|---|---|
  | OCT-H correct | 0.99 | 12° | 0.76 |
  | OCT-H wrong | 0.92 | 65° | 0.03 |
  | OCT-S correct | 1.03 | 20° | 0.64 |
  | OCT-S wrong | 1.02 | 63° | −0.10 |

  - Region holds the TG, correct vs wrong: OCT-H +22 pp [6, 41], OCT-S +16 pp [1, 32].
  - d(X, TG)/D does not separate wins from losses: OCT-H wrong / correct 0.62 [0.44, 1.12],
    OCT-S 1.07 [0.49, 1.93].
  - Whether the heading is right is the memorisation question for the OCT case study (unseen
    sites).

## Conclusions

Phase 1 interim:
- **The headline holds.** The has-X / no-X split separates every method, and has-X is the
  easy side through RTT (6.8×) and routing (6.3× the nearest-VP inflation at the same
  proximity).
- **Most of the ranking language must become tie language.**
  - On has-X, S-P, SOI, OCT-H and OCT-S are tied; SPO is not separable either.
  - On no-X, OCT-H, OCT-S and SPO form one tier.
- **Claim 3b's mechanism is wrong.** VAN's slope is not 2/3 c; VAN resembles SOI because it has
  no lower bound.
- **Claim 2c needs a closer look.** VAN's failures are has-X-only, and a third of them are
  empty without any constraint excluding the TG.

## Step + heading figure (2026-11-04)

The figure is `plot-step-heading` (`modules/figure_step_heading.py`, group block in
`pro-paper.yaml`). It writes `_cross/step-heading/pro-paper.seen/step_heading.{SOI,VAN,OCT-H,OCT-S,SPO}.png`
and `step_heading.json`.

**Panels.** Each method gets one text-free panel showing:
- the half circle;
- X_in and the TG;
- every no-X answer, seen sites only;
- the 95% site-bootstrap CI of the median step and of the median heading.

Heading is folded: the unsigned angle at X_in.

**Window.** Every panel shares one window, x ∈ [−1, 2.25], y ≤ 1.75: the union of each method's
95% window. Answers beyond it are pinned to the edge as hollow markers. The beyond-view share is
SOI 0%, VAN 0%, OCT-H 3.3%, OCT-S 3.3%, SPO 5.5%.

**Numbers.** These are identical to `c3_seen_ci.json` and `c3_seen_moved_ci.json`. Near the TG
(within 0.1 gap): OCT-H 17%, OCT-S 12%, every other method 0%.

## Fig. x-side-regions (2026-11-05)

`plot-x-side-regions` (`modules/figure_x_side_regions.py`) writes three panels to
`_cross/x-side-regions/pro-paper.seen/` plus `x_side_regions.json`:
- (a) error distance / D, every method, by side, answered TGs only;
- (b) region area / D² for SOI, VAN, OCT-H and OCT-S;
- (c) the share of regions that hold the TG.

S-P (no region) and SPO (a density, not a multilaterated region; user, 2026-11-05) are absent
from (b) and (c). The TG-to-region panel is dropped: every answer lies inside its own region
(pred-to-region = 0 at p99), so d(TG, region) ≤ the error distance in (a).

**Fix.** 3.6% of SOI regions had a NaN area. Their planar 64-gon disks overshoot |lat| > 90,
where pyproj returns NaN. `geodesic_area_km2` now clips to the lon/lat box first. After the
rerun, SOI's median area is 3.7e-3 (has-X) / 0.17 (no-X), up from 3.3e-3 / 0.17. The replay
still matches 100%.

**Correction.** VAN's has-X median error is 11.2e-3 over the TGs it answers. The 7.22e-3
quoted on 2026-11-05 counted FALLBACK points.

| median error, ×1e-3 | S-P | SOI | VAN | OCT-H | OCT-S | SPO |
|---|---|---|---|---|---|---|
| has-X | 6.18 | 5.77 | 11.2 | 0.93 | 0.93 | 37.0 |
| no-X | 136.9 | 108.1 | 67.9 | 59.5 | 80.2 | 125.0 |

## VAN has-X exclusions by side (2026-11-05, pooled `mtl_replay_tgs.pooled.parquet`, seen)

These are cited in §4.4's VAN paragraph.

| VAN | has-X | no-X |
|---|---|---|
| empty intersection | 41% | 0% |
| ≥1 kept disk misses the TG (great circle or polygon) | 84% | 14% |
| mean share of kept disks that miss the TG | 29% | 2% |
| median VPs kept | 13 | 19 |

Every empty intersection has at least one excluding disk. The far ratio is the median, over
the empty TGs, of excluder distance / TG's nearest-VP distance: 142×, with a minimum of 11×.
The 68× quoted earlier counted only the great-circle excluders.

## VAN disk slack by side (2026-11-05, scratchpad `van_slack.py`, seen)

Slack is each kept disk's upper bound over the VP's great-circle distance to the TG. It is
cited in §4.4's VAN paragraph, together with the excluded shares above.

| VAN kept disks | has-X | no-X |
|---|---|---|
| upper / d, p25 | 1.00 | 1.22 |
| upper / d, p50 | **1.01** | **1.50** |
| far VPs (> 10× the nearest-VP distance), p50 | 1.01 | 1.35 |
| far VPs, share with upper < d | 26.5% | 2.5% |

**Reading.** On has-X TGs the routing is direct, so VAN's radius sits at the true distance and
about a quarter of the disks fall short. On no-X TGs the detour inflates RTTs, which gives 35–50%
slack. So the has-X-only emptiness is a routing effect, not a small-RTT effect. The 10× cut is
an internal stratum only and is not quoted in the paper.
- **Radius-only misses, cited in the paper.** This is the great-circle share of kept disks that
  miss the TG (`excl_true_share`, mean over TGs): has-X 20%, no-X 0.6%. The polygon miss share is
  22% / 2%. The 29% / 2% above is the maximum of the two, so it mixes in the planar-polygon
  exclusions and is not used for a radius claim.
