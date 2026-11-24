# §8 latency troubleshooting: misrouting plan

Agreed 2026-11-17. Supersedes `2026-11-17-sec8-troubleshooting-plan.md` and
the mismapping half of `2026-11-17-latency-troubleshooting-design.md`.

## The experiment in one line

We emulate a misrouting incident, so we know the TG stays in its cell and the
cause is routing. A method that still places the TG in its cell tells the
operator that the server is local and that the lag comes from the path. That is
the starting point for troubleshooting.

## Operator story

1. **Trigger.** Latency reports show users in one region with high RTTs to a
   content network.
2. **Pick the TG.** The reports name the laggy TG. It has no label, so it needs
   geolocation.
3. **Measure.** The operator pings the TG from every VP. During the incident,
   the VPs in the TG's own cell are routed through a far interconnect.
4. **Geolocate.** If the estimate lands in the TG's cell, the server is local,
   and the operator turns to routing. If it lands elsewhere, the operator
   chases a mapping problem that does not exist.

## Test set

| Part | Content |
|---|---|
| TGs | mesh TGs whose cell holds at least one VP |
| Pairs | every VP to each test TG, the same pairs as the stress test |
| RTT | p5 + δ for the VPs in the TG's cell; p5 for every other VP |
| Label | the TG's cell, hidden from the methods |
| Training | mesh p5 in the same 5 folds as the stress test |
| Baseline | the same TGs under the stress test (Fig. 13a): same pairs, no incident |

**Why p5 + δ.** A detour lengthens the path, so it raises the minimum RTT that
every probe during the incident can reach. Congestion only adds queueing on
top and leaves the minimum in place. Inflating p5 therefore models a routing
problem, not congestion.

**Cell of a VP.** A VP is in the TG's cell when its nearest seed in the mesh
answer space (`answer_space.py`) is the TG's seed. That is the same partition
the evaluator scores against.

## Metric, budget, figure

- **Accuracy:** region classification accuracy, the same as in every profile.
  Here it reads as the share of incidents in which the method sends the
  operator to the routing layer.
- **Budget:** per-lookup latency at p95.
- **Figure:** Fig. 13(c), with the same Pareto axes as 13(a) and 13(b).
- **Text:**
  1. the best method within the budget;
  2. the drop of each method from the stress-test baseline on the same TGs;
  3. why: has-X TGs lose their in-cell VP, which is what S-P relies on (§6),
     while CBG keeps the constraints of every other VP.
- **Next step, mentioned but not graded:** the estimate gives the detour
  length (R's RTT minus the RTT predicted from R to the estimate). That narrows
  the search to the interconnects at that distance.
- **Limitation:** with a single cause, we show that methods avoid the wrong
  diagnosis under misrouting. We do not show that they separate it from a
  server that really is far (mismapping, future work).

## Build

1. **Script** (new, short). Per network it:
   - loads the mesh CSV and the stress-test run's answer space;
   - assigns each VP to its nearest seed;
   - writes the mesh CSV with `eval_rtt_ms` (p5 + δ in-cell, p5 elsewhere);
   - writes a pair list (`vp_id,target_id`) of every VP for each TG that has
     an in-cell VP;
   - prints a sanity report: share of TGs kept, in-cell VPs per TG, δ.
2. **Configs.** Keep `configs/pro-as0{1,2,3}-troubleshoot.yaml` on
   `traffic_weighted_csv`. Fill in the paths:
   - `mesh_csv_path`: the CSV with `eval_rtt_ms`;
   - `weighted_csv_path`: the pair list;
   - `eval_rtt_column: eval_rtt_ms`.

   The pair list only selects the TGs, since it holds every VP of each one.
   The answer space is still built over the whole mesh, so the seeds match the
   stress test.
3. **Runs:** 3 (AS-A/B/C) on the TF machine.
4. **Analysis:**
   - `plot-pareto --group pro-ts`, unchanged; it gives `pareto.cell.seen.ts`;
   - the stress-test accuracy of the same TGs for the paired drop.

## Paper edits (all in `\new{}`)

| Where | Change |
|---|---|
| §3.1 troubleshooting | The reports name the laggy TGs; the operator then measures them from every VP. Drop "a mesh cannot replace these reports … from a data source other than the mesh". |
| R1 | "the pairs in the operator's latency reports" → "every VP's pairs to the reported TGs, with the RTTs of the incident" |
| §3.2, intro | "troubleshooting tests on a separate data source" → tests on the reported TGs, measured from every VP during the incident |
| §4.1 test set, Fig. 4(c) | Troubleshooting replaces the RTTs of the mesh pairs instead of filtering them. Either Fig. 4(c) counts the incident RTTs as the other data source, or its label changes. |
| §4.2 | none: plain K-fold |
| §5 troubleshooting test set | Rewrite: emulated misrouting, p5 + δ in the TG's cell, TGs with an in-cell VP, same folds. |
| §8 | Table 2 row (test set: emulated misrouting); replace the `\rednote` with the result paragraph; Takeaways line |
| Fig. 13(c) | `figs/pareto.cell.seen.ts.pdf` replaces the TikZ placeholder |
| Intro RQ1 | fill the troubleshooting bullet |
| Limitations | single cause; mismapping as future work |
| Appendix (optional) | accuracy vs. δ |

## Open

- **δ.** Either a fixed level (proposed: one value in the paper, a sweep in
  the appendix), or a physical value per network, 2·d(X_in, X_far) / 100 ms.
- **Fig. 4(c).** Keep the "other data source" label, or relabel it.
