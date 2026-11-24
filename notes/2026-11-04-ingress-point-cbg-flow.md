# Does the ingress point explain CBG too? Proposed §5 flow (2026-11-04)

Follow-up to the §4.2 S-P baseline: S-P answers at the TG's ingress point X_in, and it is
correct only when the TG's cell holds X_in (has-X 93%, no-X 0%). This note records the user's
proposed flow for extending that argument to the CBG methods. **Every claim below is
unverified.** The verification lives in `tasks/20261104-ingress-point-cbg-verify/`.

Paper constraints still apply:
- results only as %, ρ or ratios;
- no km, ms or normalized magnitudes;
- no absolute TG/site/VP counts;
- no hand-picked thresholds quoted as evidence.

Method terms: OCT-H, OCT-S, SOI, S-P, SPO, VAN. Figure numbers are the current draft's:
- Fig. 9 = `x_cell_rtt` (per-network min RTT, has-X vs no-X);
- Fig. 11 = `spo_vs_octh_exclusive_error_cdf`;
- Fig. 12 = `spo_vs_octh_replica_spread_error`.

## 1. Accuracy splits by has-X / no-X

**Claim.** Every method does much better on has-X TGs than on no-X TGs, and X_in explains
has-X well.

- **has-X:**
  - S-P sets a strong baseline (93%);
  - OCT exceeds it (95%);
  - SOI tracks it (93%);
  - SPO follows (84%);
  - VAN falls behind through large failure (53%, 41% unanswered).
- **no-X is hard for every method:**
  - S-P 0%;
  - SOI 2%;
  - VAN 16%;
  - OCT-H leads (50%);
  - OCT-S and SPO form an equal second tier (41%).

**Why has-X is easier:**
- the nearby VPs measure smaller min RTTs;
- the nearby VPs see less indirect routing.

**Evidence:**
- **(1a) RTT advantage.** Fig. 9, pooled over networks (no per-network split yet).
- **(1b) Routing.** New scatter: min RTT against d(VP, TG) per point, with the 2/3 c line,
  coloured has-X blue and no-X orange as in Fig. 9. The expectation is that has-X shows a much
  stronger Spearman ρ than no-X.
- **(1c) Cell size.** no-X TG cells are usually larger than has-X cells.

The section then shows how the geometry and RTT factors act on each method in the two
scenarios.

## 2. CBG correctness on has-X TGs

**Good tier:**
- **(2a) SOI acts like S-P.** Most SOI answers come from a single participating VP, while the
  other methods use more than one.
  - Figure: participating-VP count per method, split into has-X and no-X bars, each stacking
    the 1-VP, 2-VP and ≥3-VP shares.
- **(2b) OCT-H and OCT-S position their intersection tightly and accurately.**
  - "Tight": box plot of intersection area per method, split by has-X / no-X.
  - "Accurate": bar plot of the ground-truth inclusion rate (the intersection contains the
    TG), per method, split by has-X / no-X.

**Bad tier:**
- **(2c) VAN falls behind.** Extremely tight constraints from distributed VPs disagree, so the
  intersection is often empty.
- **(2d) SPO's intersection is tight but inaccurate.** It usually excludes the TG, so the error
  distance is larger. When the error crosses the cell boundary, the answer fails.

## 3. CBG correctness on no-X TGs

**Linear models:**
- **(3a) SOI ≈ S-P.** Multilateration adds little point accuracy because the intersection is
  coarse (proved by a large intersection).
- **(3b) VAN ≈ SOI.** Indirect-routing points (small distance, large RTT) skew its RTT model
  toward 2/3 c, so it effectively becomes SOI and S-P.

**Non-linear models:**
- **(3c) OCT-H / OCT-S** have the smallest intersections but can still be wrong. When they are
  wrong needs characterising.
- **(3d) SPO** has a large error, but the room in large no-X cells tolerates it when the
  direction is right. A case study covers this.

## 4. Case studies: the mechanisms of the non-linear models

**(4a) OCT family.**
- **OCT-H models the RTT–distance relation with hulls.** The hulls memorise the relation very
  precisely, because replicas of the same site share a similar RTT–distance relation. This is
  strongest when the target's site lies on the hull, which is closer to overfitting.
- **OCT-S models it with a spline.** The spline blurs the replicas because it has to fit the
  trend, which is closer to generalisation.
- **Figure:** an example mapping from one VP's RTT–distance axis to its annuli on a map, to show
  how the reconstructed annuli differ.
- Overfitting vs generalisation is tested later, in the case study of when the OCT family fails
  (seen vs unseen sites, §5.4).

**(4b) SPO** models the non-linear relation with probability density functions fitted on
pooled VP data.
- Every RTT input becomes a distance smoothed toward the mean seen by all VPs.
- So the prediction is directionally correct and stable: it points to the densest region
  formed by all the measuring VPs. Evidence:
  - high accuracy in large no-X cells;
  - Fig. 12: smaller replica standard error than OCT-H.
- The trade-off is that averaging loses precise positioning. Evidence: Fig. 11, the error CDF
  of SPO-only vs OCT-H-only wins.
- **Figure:** an example of the modelling and the density formed on the map.

## Checks to keep in mind (from earlier findings, not yet re-run)

- **OCT vs S-P on has-X (95 vs 93) may be noise.**
  - The four top methods are statistically tied at every rung under the site bootstrap
    ([[finding_top4_not_separable]]).
  - So "OCT exceeds S-P" needs a paired site bootstrap before it is stated.
- **SOI's single VP is the disk-inclusion filter.**
  - The SOI run outputs already show a median of 1 participating VP. That fits (2a) and
    matches the existing §5.1 SOI argument.
- **What SPO's MTL is in the current runs needs checking first.**
  - The SPO runs report `vertex_list` intersections over all VPs.
  - An older finding says spotter_* runs Octant hard geometry with a MAP centre
    ([[finding_spotter_mtl_not_spotter]]).
  - Which of these is true decides what "SPO's intersection" means for (2b), (2d) and (4b).
- **SPO and "truth inclusion" have been seen before.**
  - SPO's accuracy has been seen to be almost entirely EXCLUSIVE-but-correct: the truth lies
    outside the region, yet the cell is correct ([[finding_exclusive_region_verified]]).
  - That supports (2d) and (3d).
- **The VAN-vs-SOI slope in (3b) cuts against the claim on one VP.**
  - One sampled VP has a VAN upper bound of about 0.70× SOI's: tighter, not equal.
  - (3b) has to be tested on the whole slope distribution.
- **The no-X gains are partly memorisation.**
  - no-X accuracy, seen → unseen: OCT-H 50→21, OCT-S 41→24, SPO 41→40.
  - That supports (4a) and (4b). See [[finding_allfail_cohort_mechanisms]].
- **The cell-size comparison in (1c) has a definition problem.**
  - Unbounded Voronoi cells have unbounded area at the periphery.
  - The comparison needs a bounded definition: clipped to the footprint, or seed-to-boundary
    distance.

## Verification status (2026-11-04, Phase 1)

The details are in `tasks/20261104-ingress-point-cbg-verify/report.md`.

**Confirmed:**
- **1 / 1a** has-X is easier: min RTT no-X / has-X = 6.8×, AUC 0.95.
- **1b** less indirect routing, with a reshaped test: at about the same nearest-VP proximity
  (1.14×), the nearest VP's RTT inflation is 6.3× higher on no-X.
- **2a** SOI answers from a single VP on 63% of has-X TGs; the other methods use ≥3 VPs.
- **4b** SPO maps RTT to distance with one pooled curve (R² 0.99).

**Reshaped:**
- **1 rankings.**
  - On has-X, S-P, SOI, OCT-H and OCT-S are tied, and SPO is not separable from them.
  - On no-X, OCT-H, OCT-S and SPO form one tier (paired site bootstrap).
- **1b as a point scatter** does not show the expected ρ gap. Use the per-TG ρ distribution
  instead: p10 0.89 vs 0.42.
- **2c.** VAN's empty intersections are has-X only (41% of has-X). A third of them have no
  constraint that excludes the TG.
- **3b.** VAN's upper bound is 0.66× of 2/3 c, not 2/3 c. VAN ≈ SOI because it has no lower
  bound. VAN's no-X answer matches SOI's for 62% of TGs.

**Supported:**
- **2d.** 31% of SPO's per-VP annuli exclude the TG, against ≤14% for the others.
- **4a.** The seen → unseen drop on no-X is −28.5 pp for OCT-H, −17.0 pp for OCT-S and −1.0 pp
  for SPO.

**Pending (region reconstruction):** 1c, 2b, 2d region-level, 3a area, 3c, 3d, and the 4a/4b
case figures.

## Verification status (2026-11-04, cell margin)

- **1c REFUTED.**
  - no-X TGs do not have more room in their cells. The direction-averaged margin m̄/D gives
    no-X / has-X = 0.72 [0.41, 1.11], and closed-only 0.98.
  - Drop "no-X cells are larger" from the "why has-X is easier" argument.
- **3d RESHAPED.**
  - SPO's no-X tolerance is about direction, not cell size.
  - Its errors point where the cell has 1.4× more room than OCT-H's or S-P's errors do
    (separable, seen and unseen).
  - Every method errs toward the nearer cell boundary, SPO least (margin along the error
    direction / m̄: SPO 0.82 … VAN 0.49).

## Statistics: open decisions (2026-11-04)

### What our intervals are

Every interval in §5 is a **paired site bootstrap**:
- 2,000 resamples, with a fixed seed.
- Each resample draws sites with replacement, as many sites as the data have. A site's
  replicas come along together.
- The statistic (median step, median heading, accuracy, ratio) is recomputed on the pooled
  answers of the drawn sites.
- The interval is the 2.5th–97.5th percentile of the 2,000 values.

Every method has the same site set on no-X, so all methods share the same draws (common random
numbers). Cross-method claims use the **difference inside each resample** (paired), never
overlapping single-method intervals.

### Recommendation (pending the user's decision)

- **Cross-method claims:** keep the paired site bootstrap for every one.
- **Robustness check:** add a site-level paired Wilcoxon signed-rank test (or a site-level
  permutation test) for the headline comparisons, especially the AS-A case study.
  - The AS-A no-X subset covers only about a quarter of its sites, so percentile intervals
    there may undercover.
  - The tests: collapse each site to one value per method, then test method A vs method B
    across sites.
- **Single-method values:** report without intervals unless the sentence compares them.
- **has-X vs no-X gaps within a method** are large enough that one sentence covers them.
- **Offered:** run the Wilcoxon check on every claim currently stated as separable or tied.
  Not run yet.

### Citation for the bootstrap (to add to the paper's methodology; verify the bib details)

There is currently no bootstrap reference in the paper's `.tex` or `.bib`, although Table 1's
ties and §5's intervals rely on it.

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics*.
  The bootstrap itself.
- Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
  Percentile intervals; the standard reference.
- Davison, A. C., Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge
  University Press. Resampling at the top level of hierarchical data, i.e. our sites.
- Field, C. A., Welsh, A. H. (2007). Bootstrapping clustered data. *JRSS Series B*. A formal
  treatment of cluster resampling.

Draft sentence:

> We report 95% percentile intervals from 2,000 bootstrap resamples of sites (replicas of a
> site are resampled together) [Efron & Tibshirani 1993; Davison & Hinkley 1997], and compare
> methods with paired differences on the same resamples.
