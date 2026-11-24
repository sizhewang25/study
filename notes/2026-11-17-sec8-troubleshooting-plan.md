# §8 latency troubleshooting: modification plan

> **Superseded** by `2026-11-17-sec8-troubleshooting-misrouting-plan.md` (misrouting only, mesh pairs, p5 + δ in the TG's cell).

Decision (2026-11-17): §8 stays an **evaluation**. The latency-troubleshooting
profile is tested on **emulated latency reports** of two incidents with a known
cause, with the TG labels hidden from the methods. Details of the build:
`notes/2026-11-17-latency-troubleshooting-design.md`.

## What we add

| Part | Content |
|---|---|
| Incidents | **Misrouting**: a region R's ingress goes to a far interconnect X_far, then back to the near TG; R's RTTs are inflated by the detour, the other VPs keep p5. **Mismapping**: R is served by a far TG near X_far, all at real mesh p5. |
| Test set | each laggy TG with every VP that carries its traffic, as in the observability test set; equal shares of the two incidents per content network |
| Training | the mesh p5 in the same 5 folds as the other profiles |
| Metric | region classification accuracy (R2), unchanged. A correct region leads to the right diagnosis (server far → mapping; server near → path), so accuracy is a lower bound on the diagnosis rate. |
| Budget | per-lookup latency at p95 (R3), unchanged |
| Figure | Fig. 13(c): same Pareto axes as 13(a) and 13(b) |

## How it fits the paper

| Paper element | Current text | Fits because | Edit |
|---|---|---|---|
| §3.1 objective | reports of high RTTs; geolocation shows "which sites serve the affected users, a starting point for finding the routing or steering issue" | misrouting = routing issue, mismapping = steering issue; the far/near site is exactly what geolocation shows | none |
| §3.1 "a mesh cannot replace these reports" | the mesh does not reveal which pairs are laggy | still true: the incident picks the pairs and inflates the RTTs; the mesh only supplies the base RTTs | none |
| R1 objective-specific pairs | "the pairs in the operator's latency reports" | the report's pairs = the VPs that carry the laggy TG's traffic | none |
| R2 regional attribution | region accuracy | unchanged metric | none |
| R3 cost | "the latency per lookup matters" | the per-lookup budget | none |
| §3.2 | "troubleshooting tests on a separate data source" | the emulated reports are that source | none |
| §4.1 test set, Fig. 4(c) | "a separate data source … e.g., the passive latency reports" | emulated reports fill that slot | add "which we emulate (§5)" |
| §4.2 split | (2) separate source: "train on the whole mesh, hold out the test TG" | the emulated TGs are mesh TGs, so they reuse the K folds | add one clause: a source whose TGs come from the mesh reuses its folds |
| §5 troubleshooting test set | "passive latency measurements … RTTs observed in the passive data" | — | rewrite (below) |
| Intro, framework paragraph | "passive measurements from VPs that observe high latency" | — | "latency reports, which we emulate with two incidents of known cause" |

## Edits by section (all in `\new{}`)

1. **§5 Troubleshooting test set** (methodology.tex). Rewrite the paragraph:
   - real reports with a known cause are not available, so we emulate them on the mesh;
   - the two incidents and how each is built;
   - labels hidden, the folds reused.
2. **§4.1 test set** (framework.tex). Add "which we emulate (\S\ref{sec:methodology})" after the passive latency reports.
3. **§4.2 split** (framework.tex). Add the clause on sources whose TGs come from the mesh.
4. **§8** (comprehensive-eval.tex):
   - Table 2 row: keep it, and set the test set to "Emulated latency reports".
   - Replace the `\rednote` placeholder with the troubleshooting paragraph:
     - the frontier and the best method within the budget;
     - accuracy per incident, read as the diagnosis rate;
     - the drop against the same TGs under observability.
   - Fill the troubleshooting line of the Takeaways.
5. **Fig. 13(c)** (eval-on-overhead.tex). Replace the TikZ placeholder with `figs/pareto.cell.seen.ts.pdf`.
6. **Intro.** Reword the framework paragraph, and fill the RQ1 troubleshooting bullet with the §8 result.
7. **Appendix (new, short).** Accuracy against the distance to X_far, and the variant that keeps only R's VPs.

## Work order

1. Builder script for the two incidents, plus a sanity report. *(framework)*
2. Six runs (AS-A/B/C × two incidents) on the TF machine; group `pro-ts`. *(framework)*
3. Fig. 13(c), accuracy per incident, the paired drop. *(framework)*
4. Edits 1–3 and 6 (text only). These can start now. *(paper)*
5. Edits 4, 5 and 7, once the numbers exist. *(paper)*

## Still open

- Region R: an answer-space cell (proposed) or a metro.
- Distance to X_far for the main figure.
- The per-lookup budget value.
