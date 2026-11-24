# Latency troubleshooting profile: design (2026-11-17)

> **Superseded** by `2026-11-17-sec8-troubleshooting-misrouting-plan.md` (misrouting only, mesh pairs, p5 + δ in the TG's cell).

Design of the third objective profile of paper §8 (Table 2, Fig. 13c).
Collaborator-facing summary and decision list:
[Latency troubleshooting in §8: decision and plan](https://claude.ai/artifact/J9HXSGrq1dqjLxeNiE6dkj).

## 1. Framing decision

§8 is an **evaluation**: every profile has a test set with ground truth, a
precision requirement and a runtime budget. Troubleshooting is evaluated on
**emulated incidents whose cause is injected**, with the labels hidden from
the methods. This answers the "application" question without a loop:

- An application result is circular when the cause is inferred from the
  method's own estimate, when the estimate→cause rule is chosen after seeing
  the outputs, or when the diagnosing method also supplied the labels.
- With the cause injected (or taken from an incident ticket) and the rule
  fixed beforehand, the application is an evaluation with a second label.

The diagnostic question geolocation answers: is a laggy TG's server **far**
from its users (mismapping) or **near** with a bad path (misrouting)?

- A correct region implies the right diagnosis; the converse fails (a wrong
  cell on the right side of near/far still diagnoses right). So **region
  accuracy ≤ diagnosis rate**: a lower bound.
- Out of scope: misrouting vs. congestion (TG near in both; needs the RTT
  pattern, not a location), and naming the misconfigured interconnect (a new
  output with its own precision requirement).

## 2. Objective profile

P = (T, A, B):

- **T, test set**: test TGs, each with input pairs {(VP, RTT)} and a hidden
  label (its site's cell). From a mesh filter (weights + threshold) or another
  data source (pairs/RTTs not the mesh p5). Training is the mesh p5 in the
  same K = 5 folds for every profile, so a profile changes only the test side.
- **A, precision requirement**: Region for all three profiles. Region
  accuracy = share of test TGs whose estimate falls in the TG's cell;
  unanswered = wrong.
- **B, runtime budget**: total per refresh, or per lookup.
- **Best method under P**: the most accurate Pareto-frontier method that meets
  B; among ties, the fastest.

| Profile | T | A | B |
|---|---|---|---|
| Stress test | mesh, uniform weights | Region | none (report runtime per TG) |
| Content-steering observability | mesh, traffic-weight filter | Region | daily refresh of 1M IPs |
| Latency troubleshooting | emulated reports: misrouting + mismapping, balanced | Region | per lookup, p95 |

## 3. Test set

A **report** = (region R, laggy TG). Input pairs = every VP the traffic logs
associate with that TG (the observability pairs). Two incidents, equal TG
counts per incident in every network.

### Misrouting (ingress to a far interconnect; TG stays near)

1. Pick TG *g*; R = the cell holding most of *g*'s traffic-log VPs.
2. Pairs: all traffic-log VPs of *g*.
3. RTT: VPs outside R keep p5. VPs v in R get p5 + Δ,

       Δ_ms = [d(v, X_far) + d(X_far, g) − d(v, X_in) − d(X_in, g)] / 100

   (100 km/ms = 2/3 c, round trip included). X_in = interconnect nearest *g*;
   X_far = a PNI at least D_far from X_in. Routing geometry:
   `route_edges` in `scripts/analysis/v5/modules/icd_assumption.py`.
4. Label: *g*'s cell. Right diagnosis: near → path.

### Mismapping (region R served by a far TG)

1. For the same R, pick *g_far* at a site **in the X_far area** (matched far
   location: both incidents send R's traffic to X_far, so RTT size alone cannot
   tell them apart).
2. Pairs: all traffic-log VPs of *g_far* (its home VPs + R's VPs), at their
   real mesh p5. Nothing synthesized.
3. Label: *g_far*'s cell. Right diagnosis: far → mapping.

### Leakage

Every test TG sits in its own fold and is held out of training; training never
sees the inflation. Non-R pairs of a misrouting TG equal its observability
test pairs → TG-paired baseline. No TG plays both roles within a network.

### Files and configs

Per network:

- one mesh CSV: `rtt_ms` (p5) + `eval_rtt_misroute_ms` (p5 + Δ on R pairs,
  p5 elsewhere);
- `…ts-misroute.pairs.csv`, `…ts-mismap.pairs.csv` (`vp_id,target_id`).

Runs (separate, since `target_id` is unique within a run):

- `pro-as0N-ts-misroute`: `traffic_weighted_csv`,
  `weighted_csv_path` = misroute pairs, `eval_rtt_column: eval_rtt_misroute_ms`;
- `pro-as0N-ts-mismap`: same source, mismap pairs, no eval column.

The current `configs/pro-as0{1,2,3}-troubleshoot.yaml` (placeholders) become
these six; `configs/groups/pro-ts.yaml` lists all six under `seen`. New code:
one builder script, plus a sanity report (incident balance per network, Δ per
pair, inflated-pair share per TG, no TG in two roles).

## 4. Pareto figure (Fig. 13c)

- Group `pro-ts`, 6 seen runs; `plot-pareto --group pro-ts` unchanged
  (`figure_pareto.py` pools TGs across runs, TG-weighted).
- **y**: pooled region accuracy. Equal incident shares → balanced accuracy;
  an always-"near" method scores ≤ 50%.
- **x**: runtime per TG; per-lookup budget as a vertical line, met if a
  method's p95 per-TG runtime is below it.
- **Bars**: min–max over the 6 datasets. **Ties**: a method leads only if
  ahead in all 6 (`pareto.pairs.csv`).
- Registry: `pareto.cell.seen.ts` (already in `paper_figures.py`, PENDING in
  the test).

## 5. Analysis

1. Best method within the budget (frontier).
2. Accuracy per incident = diagnosis-rate lower bound (`plot-outcome-bars`
   `layout: compare`, one bar per run).
3. Paired drop: misrouting TGs vs. the same TGs under observability;
   site-clustered bootstrap (~20 replicas per site, small effective n).
4. Deviations only, by inflated-pair share per TG (1–2-VP TGs are fully
   inflated = uniform case) and has-X / no-X, as in §6.
5. Appendix: D_far sweep; R-only VP variant; error distance for reference.

Hypothesis: S-P does well on mismapping (home VPs of *g_far* not inflated) and
loses on misrouting when R's inflation moves the minimum RTT onto a VP outside
R.

Conventions: percentages only, AS-A/B/C, OCT-H/OCT-S/SOI/S-P/SPO/VAN.

## 6. Open decisions

| Decision | Proposed default |
|---|---|
| §8 claim | evaluation on emulated incidents; case study only with a ticket |
| Incidents | misrouting + mismapping (misrouting alone rewards always-"near") |
| Region R | answer-space cell (same unit as the label) |
| X_far | one level in the paper, distance sweep in the appendix |
| VPs fed in | all traffic-log VPs; R-only in the appendix |
| Replicas | one per report |
| Per-lookup budget | open |
| §4.2 text | add a clause: emulated reports reuse the mesh folds (path 1), not "train on whole mesh, hold out" |

## 7. Where the real mesh week fits

The hourly mesh (5 probes/h, 168 h, operator machine) can replay real events
for a later variant: a rise in the hourly minimum = path change (misrouting
signature); a stable minimum with rising upper RTTs = queueing. Detected
events would need an incident ticket to count as ground truth (§1); without
one they stay illustrations.
