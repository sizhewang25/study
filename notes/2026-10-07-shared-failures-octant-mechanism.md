# Shared failures: when every method misses, and why Octant's memorization does not save them (2026-10-07)

Pro meshes (`pro-paper` group: `pro-as0{1,2,3}-mesh`), seen-site regime, cell (unbounded)
accuracy, the paper's six methods. A **shared failure** is a TG that no method classifies
correctly: the `(none)` column of the correct UpSet (§5.3).

Distances are normalized ×10⁻³ (d/D). RTTs are min-max normalized (r/R_max) unless given in
ms. Counts appear only where they help a check; the paper prints shares.

## 1. Who the shared failures are

- **Size.** 8.9% of TGs at 11 of 65 sites (17% of sites). Spread evenly across networks:
  AS-A 7.8%, AS-B 9.2%, AS-C 9.6%.
- **Almost all no-X.** 97% are no-X, i.e. the TG's own cell does not hold its interconnect
  (cluster C2). That is 18% of the no-X group, against 0.4% of the has-X group. The has-X
  exceptions are the AS-A C3 TGs, whose minimum RTT is inflated from every VP (0.69).
- **A site property, not a TG property.**
  - Four fifths of the cohort sit at 5 sites, 8% of all sites: 2 where every replica fails
    and 3 where 15–17 of 20 fail.
  - Where only some replicas fail, their site-mates have identical min RTT and Δ_VP, and the
    site-mates that succeed are won by OCT-H/OCT-S alone.
- **Compared with all TGs:**

  | | shared failures | some method correct |
  |---|---|---|
  | distance to nearest interconnect, p50 | 95.9 | 6.35 |
  | Δ_VP, p50 | 152 | 11.8 |
  | min RTT, p50 | 0.114 | 0.029 |
  | nearest VP, p50 | 3.31 | 3.13 |
  | peripheral cell | 21% | 33% |
  | seed shared with another site | 0% | 14% |

- **Compared with the other no-X TGs, they are not distinctive.**
  - Distance to the interconnect: p50 96 vs 88.
  - Min RTT: p50 0.114 vs 0.114.
  - Peripheral cell: 19% vs 22%.
  - Only Δ_VP is somewhat higher: p50 152 vs 99.
- **Who rescues the other no-X TGs:** OCT-H 61%, OCT-S 50%, SPO 50%, VAN 19%, SOI 3%, S-P 0%.
- **Under unseen sites (LOSO) the cohort doubles:** 17.3% of TGs, 37% of no-X, 0% of has-X.
  Part of what rescues no-X TGs under seen sites is labels at the TG's own site.

## 2. How the methods miss

- **All six answer every shared-failure TG.** They are wrong, not unanswered; even VAN answers
  all of them.
- **Median pixel distance from the TG:** S-P 12, SOI 11, SPO 12, VAN 7, OCT-H 6, OCT-S 6.
  10–13% of Octant's misses are within 2 pixels (a neighbouring cell).
- **S-P always lands in an interconnect's cell.**
- **Progress from the interconnect X toward the TG**, measured as 1 − d(pred, TG)/d(X, TG):

  | | OCT-H | OCT-S | VAN | SOI | S-P | SPO |
  |---|---|---|---|---|---|---|
  | no-X TGs some method rescues | +0.49 | +0.04 | +0.26 | +0.01 | 0.00 | −0.14 |
  | shared failures | −0.32 | −0.29 | +0.16 | −0.01 | −0.01 | −0.46 |

  On shared failures, no method moves meaningfully toward the TG.
- **Outcome map.** The `wrong` cohort map for these TGs shows:
  - S-P, SOI and VAN on a few interconnect cells;
  - Octant stopping beside the right cell;
  - SPO at a consistent offset, and in AS-A off the map (north).

  It was built with:

  ```bash
  python -m scripts.analysis.v5.cli plot-outcome-map --group pro-paper \
    --run-id pro-as01-mesh --run-id pro-as02-mesh --run-id pro-as03-mesh -c wrong \
    --method shortest_ping --method million_scale_cbg --method vanilla_cbg \
    --method octant_cbg_hull --method octant_cbg_spl --method spotter_cbg \
    --tg-csv outputs/analysis/v5/_cross/classify/pro-paper.seen/correct_upset.pooled.cell.membership.csv \
    --tg-query "n_correct == 0" --tag none
  ```

  Output: `_cross/outcome-map/pro-paper.seen/outcome_map.none.wrong.{png,csv,manifest.json}`.

## 3. Why OCT-H's memorization fails on these sites

The question: under seen sites the TG's own replicas are in training, so every VP's
convex-hull bounds should admit the TG. Why does Octant still answer the wrong cell?

The comparison groups are no-X TGs only:
- OCT-H right (300);
- shared failures (110);
- OCT-H wrong but another method right (191).

The per-VP annuli are read from each TG's stored `mtl_participants` (RTT, lower and upper
bound, VP coordinates), and OCT-H's face selection is replayed with
`octant_geolocation.compute_feasible_region_weighted`. The replay reproduces every stored
prediction.

### Hypotheses rejected

| Hypothesis | Test | Result |
|---|---|---|
| RTTs inflated relative to rescued sites | RTT ÷ speed-of-Internet minimum, heaviest 10% of VPs | 2.23 vs 2.10 (OCT-H right). The inflated ones are "OCT-H wrong, other right" (2.69). |
| Not peripheral, so confused with other cells | peripheral share; margin to the cell boundary | 19% vs 21%; margin 66 vs 78. Weak at most. |
| Replicas' RTTs spread more, so the TG falls in a different 5 ms bin | per site: RTT sd across replicas at each VP | 0.083 ms at mostly-shared-failure sites vs 0.146 ms at mostly-OCT-H-right sites; 12 of 16 OCT-H-right sites spread more. A replica's own deviation from its site-mates: 0.094 vs 0.083 ms. |
| The 1/RTT² weight cannot lift the true intersection | replay with uniform, 1/RTT, 1/RTT², 1/RTT⁴ | Truth in the winning face 0% under all four; winning-face centroid in the right cell 6 / 5 / 4 / 6%. |
| The Monte Carlo medoid estimates badly | where is the winning face relative to the truth? | It is a separate region, not touching the truth. App. B already shows the geometric centroid changes nothing. |

On the weight scorer, two more observations:
- For 61% of shared failures, the winning face lies inside every annulus, so it holds the
  largest possible weight under any weighting. The truth's annulus set is never a superset of
  the winning face's (0%).
- The annuli that exclude the truth have lower RTTs than the median participant (23 vs
  26 ms), so 1/RTT² even favours them.

### What memorization actually does

| | OCT-H right | shared failures |
|---|---|---|
| truth inside every annulus, on the sphere, within 1 km | 79% | 77% |
| truth inside every annulus, on the sphere, within 25 km | 99% | 98% |
| annuli with the truth exactly on their edge (p50) | 1 | 4 |
| truth inside every annulus in OCT-H's planar geometry | 23% | 0% |

Memorization does admit the TG, but only at the edge of a few VPs' annuli. Those are the VPs
for which the site's replicas are the extreme points of the hull. The other VPs' bounds come
from other sites.

OCT-H draws annuli as 64-gon polygons in lon/lat degrees with a flat scale (111 km/deg,
longitude scaled at the VP's latitude), so an edge point falls just outside. This planar
artifact is secondary:
- with every bound widened by 1% (≈ exact geometry), the truth is in the winning face for
  25% of shared failures, from 0%;
- the winning-face centroid lands in the right cell for 20%, from 4%.

### The mechanism

With bounds widened 1% (≈ exact spherical geometry):

| | OCT-H right | shared failures |
|---|---|---|
| truth admitted by every annulus | 55% | 49% |
| size of the truth's own agreement region (p50 extent) | **89** | **7.2** |
| two or more disjoint regions admitted by every annulus | 22% | **46%** |
| truth → winning face, p50 (stored bounds) | 0.47 (touching) | 53 near misses / 131 far misses |

The chain:
1. The site's replicas sit at the edge of a few VPs' hulls, so the TG's region of agreement
   is a sliver at the edge of those annuli.
2. Another, larger region elsewhere is admitted by the same annuli, for about half of the
   TGs as a separate component.
3. Every annulus admits both regions, so no weighting can separate them, and the face
   selection never keeps the sliver. The planar polygons trim the sliver first.
4. The medoid of the chosen region lies in a neighbouring cell (near misses) or a distant
   one (far misses).

At OCT-H-right sites the TG's agreement region is large and usually the only one (78%). The
winning face touches the truth, and its medoid lands in the right cell, although it contains
the exact truth only 23% of the time.

### Per failure mode: what keeps the truth's face out

The OCT-H outcome map of the cohort shows three failure modes:
1. AS-A's inflated-RTT TGs;
2. near misses in AS-B/C, where cells are dense (≤ 8 pixels);
3. far misses in AS-B/C, in mid regions without an interconnect (> 8 pixels).

Replaying each TG's full arrangement (every face, not just the winner) shows that **a face
holding the truth always exists**. It loses on weight, and the annuli that exclude it differ
by mode.

| | AS-B/C far (3) | AS-B/C near (2) | AS-A (1) | OCT-H right, AS-B/C |
|---|---|---|---|---|
| truth's face weight / winning face weight (p50) | 0.87 / 1.00 | 0.91 / 1.00 | 0.12 / 0.28 | 0.96 / 1.00 |
| truth's face rank (p50) | 56 | 54 | ~1,000+ | 17 |
| annuli excluding the truth: inner / outer (p50) | 3 / 0 | 2 / 0 | 5–6 / 33–37 | 1 / 0 |
| weight of the excluding inner rings (p50) | 0.12 | 0.09 | 0.11 | 0.04 |
| nearest VP's inner ring excludes the truth | 55% | 90% | 47% (far) / 9% (near) | 49% |
| one of the nearest 3 VPs' inner rings excludes it | 100% | 92% | 88% / 45% | 50% |
| drop only the excluding inner rings: truth in winning face / right cell | 39% / 64% | 86% / 73% | 0% / 0–6% | 80% / 96% |
| bounds widened 1%: truth in winning face / right cell | 27% / 36% | 39% / 16% | 0% / 6–9% | 43% / 98% |

The excluding rings are tight, not wrong. On the sphere, at least 90% of them admit the truth
(p90 of the gap is 0 km); still, 27% of mode-3 TGs have one ring that excludes it by more
than 1 km. For the tight ones, memorization puts the site's replicas at the edge of the
hull, so the bound equals the TG's distance exactly, and OCT-H's planar polygons decide which
side of that edge the truth falls on. Example: tg-909dfb2 (AS-C, mode 3), the four VPs with tight lower bounds, the
first three of which exclude it:

| VP distance (×10⁻³) | lower bound (×10⁻³) | lower bound − distance | truth inside the ring? |
|---|---|---|---|
| 1.246 | 1.246 | 0.000 km | no, in the hole |
| 60.73 | 60.73 | 0.000 km | no, in the hole |
| 94.22 | 94.22 | 0.000 km | no, in the hole |
| 65.38 | 65.38 | 0.000 km | yes |

Mode by mode:
- **Modes 2 and 3 (AS-B/C):**
  - The truth's whole shortfall is the weight of a few tight inner rings, usually including
    one of the nearest VPs.
  - With those rings dropped, the truth's face reaches full weight. Even then it only ties
    with a separate region that every annulus also admits. The tie goes to whichever face
    comes first, which is why far misses persist (39% rescued in face, 64% in cell).
- **Mode 1 (AS-A, inflated RTTs):** the opposite edge.
  - At its inflated RTTs the site sets the *upper* edge of the hulls, so the truth sits on the
    outer ring of about 35 annuli.
  - No face anywhere holds more than 0.28 of the weight.
  - Neither dropping inner rings nor 1% widening rescues any of these TGs.

**It is not RTT size or the weighting.** It is tempting to read the shortfall as "the
target's RTTs are large next to the VPs near X, so its face never gathers enough weight." The
measurements contradict this:
- uniform, 1/RTT, 1/RTT² and 1/RTT⁴ weights all give 0% truth in the winning face;
- the excluding rings have *lower* RTTs than the median participant (23 vs 26 ms);
- min RTT is the same as for the other no-X TGs (p50 0.114 for both).

Restated:

> OCT-H misses because the target's region of agreement touches the edge of a few VPs' rings,
> so a tiny geometry error excludes it, while a separate region elsewhere is admitted by every
> ring and wins the tie.

**Open:** where that competing region sits. It is untested whether it lies around X, i.e.
whether the VPs near X create it. OCT-H's progress score on these TGs is −0.32: its answer is
farther from the TG than X is, so it is not simply pulled toward X. The next check is the
distance from the winning face to X versus its distance to the TG, for the far misses.

**Consequences.**
- Fixing the projection (1% widening) rescues about a fifth of the shared failures in cell
  terms: roughly 22 TGs, 1.7% of all.
- Treating the tight inner edges correctly rescues more in modes 2 and 3 (64% of mode 3 in
  cell terms). The remainder are genuine ties between the target and a separate full-agreement
  region.
- No weighting rescues them.
- In modes 2 and 3 the bounds do point at the target; edge handling and ties lose it.
- Mode 1 is a different case: there is no high-agreement face at all.
- Without the site's replicas (unseen sites), the bounds no longer touch the truth, and the
  cohort doubles.

## 4. For the paper (§5.3 "Shared failures")

A draft paragraph was proposed in the session. Before any number goes into the text it needs
an artifact. Today only the 9% / 17% are artifact-backed (`correct_upset…intersections.csv`).

To wire:
- a `none` row in `plot-correct-upset`'s nesting table: has-X share; share of the no-X and
  has-X groups; site concentration; median pixel miss per method; progress toward the TG;
- the unseen-site intersections, via `plot-correct-upset` on the LOSO runs;
- a "shared failures" table in `report-paper` §5.

The Octant mechanism (section 3) is implementation-level: suited to the Octant subsection's
mechanism sketch or Appendix B, not the main text.

## Scripts (session scratchpad, not in the repo)

They live under
`/tmp/claude-1000/-home-nuwinslab-workspace-atnt-cbg-framework/5f2e25d7-b0a8-40e9-afb7-b521d01b05eb/scratchpad/`,
which is temporary. Move them into `tasks/` or a module before relying on them.

| Script | What it does |
|---|---|
| `none_cohort.py` | cohort profile: networks, sides, clusters, sites, geometry, pixel misses |
| `none_pull.py` | progress from the interconnect toward the TG, per method |
| `oct_fail.py`, `oct_fail2.py` | inflation, margin, width, support; per-TG `oct_fail.csv` |
| `oct_fail3.py`, `oct_fail4.py` | admission of the truth, great-circle vs OCT-H's planar geometry |
| `oct_replay.py` | exact replay of the top face: stored vs bounds widened 1% |
| `oct_weights.py`, `oct_weights_replay.py` | weight-independence counts; replay under 4 weightings |
| `replica_spread.py` | replica RTT spread per site and VP |
| `oct_face.py`, `oct_ties.py` | truth vs winning face; disjoint full-agreement regions |
| `oct_truthface.py` | full arrangement: the truth's face, its weight and rank; excluding rings inner/outer; drop-inner-ring replays |
| `oct_nearest_inner.py` | per-VP rings vs the truth (`oct_nearest_inner.csv`); nearest-VP exclusion |
