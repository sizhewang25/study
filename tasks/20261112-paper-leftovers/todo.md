# Paper Leftovers — Todo

## Phase 0: Setup & Discovery
- [ ] Confirm which run Fig. 15 (Pareto, paper copy) was drawn from (traced default root or `v2-notrace`)
- [ ] Decide whether the LOSO and traffic-filtered benchmarks get an untraced rerun (needed for unseen/TF runtimes)
- [ ] Collect the missing sources from the user (list in Phase 2)

## Phase 1: Stale runtimes (§7, Table 4, Fig. 15)
- [ ] §7 seen-site paragraph: OCT-H 4.9 s → 1.3 s, OCT-S 3.8 s → untraced value, SPO 172 ms → 44 ms, SOI 23 ms → 3.8 ms, "29× faster" → recomputed ratio
- [ ] §7 budget sentence: "within two hours" / "about five days" → "under 30 minutes" / "about 1.7 days" (as §6)
- [ ] Rerun LOSO (and TF) untraced; rerun `plot-pareto --group pro-paper` and `check-timing`
- [ ] §7 unseen-site paragraph (SPO 177 ms, OCT-S 2.4 s, OCT-H 2.3 s, "an order of magnitude faster") and Table 4 rules from the new runtimes
- [ ] Copy the new Pareto PDFs into `figs/`; check the frontier membership did not change

## Phase 2: Unwritten content and citations
- [ ] Intro, second benchmarking finding: replace the TODO with OCT-H 74% → 58% and SPO 64% → 62% (seen → unseen)
- [ ] §8 Discussion & Limitation: write from the three stub lines (route distance, more filters, anycast)
- [ ] Appendix D case studies: Octant (moves toward the TG when site-mates were in training; no-X loss at unseen sites) and Spotter (matches OCT-S at a wider θ; keeps no-X accuracy at unseen sites). §5.3 and §7 point here
- [ ] Appendix C: write the listed details (hull binning, OCT-S spline + 90% widening, SPO μ/log-σ fit, 1/r² weights, density grid, medoid sample size, departures); decide on the EST-time note; clear both `newtext` blocks
- [ ] Ethics, Open Science, Generative AI appendices: replace the template text
- [ ] Citations: §2.1 BGP ingress stability; §2.2 S-P (empty `\citeneeded{}`) and 2/3c in fiber; §2.3 collaboration platform, volunteer platform, Alidade, three empty `\cite{}`; §4 UN/LOCODE, IP block reallocation (+ "what granularity?")
- [ ] One source per method: intro cites S-P and SOI to `Katz-Bassett:imc06`, §2.2 to `hu:imc12` / `darwich:imc23`

## Phase 3: Text glitches
- [ ] §2.3 Motivation fragment: "Prioritizing content-server IPs by traffic volume and checking…" (no main verb)
- [ ] §5.3: drop `\textsf{}` on 6.8×, 0.42, 0.89 (verify the numbers first)
- [ ] §2: double "first" (L8); "from \emph{vantage point} (VPs) hosts" (L22); comma splice (L44); clear today's `\new{}` marks once accepted
- [ ] §3.2: sentence starting with "~\cite{darwich:imc23} introduces"; "reduce the amount of disks"
- [ ] SPO EST wording: §3.2 "where the joint density peaks" vs Appendix C "geometric centroid of that region" — make them agree
- [ ] Semicolons: §6 MTL footnote; §7 "tie on accuracy; and SPO"; §3.3 "assumption; for instance"; Appendix C Octant paragraph
- [ ] Optional: rename `sec:discssion` → `sec:discussion` (all refs)

## Phase 4: Verification
- [ ] Build: exit 0, no undefined refs/citations, no float warnings
- [ ] `pdftotext` sweep finds no `[TODO`, `[Note:`, `[cite:`, `[?]` or `[]`
- [ ] Runtimes agree across intro, §6, §7, Table 4, Figs. 14–15
- [ ] Confidentiality grep: no absolute TG/site counts or km/ms data values
- [ ] Fetch the Overleaf sync branch, merge, push `main` to `overleaf`
