# Paper review: completeness, flow, page budget (2026-10-15)

Review of `cbg-benchmark-paper/main.tex` (all `\input` sections + appendices) at the state of
2026-10-15. Two sources of comments:

- **[S]** Sizhe's comments (decisions and direction).
- **[C]** Claude's review comments.

Scope decision **[S]**: leave the **Introduction** as is for now. The work is to align §2
Motivation with §3–§8, which were written by two different people.

Section numbers follow the compiled PDF: §1 Intro, §2 Motivation, §3 Methodology, §4 Error
distance, §5 Region classification, §6 Overhead, §7 SOTA, §8 Discussion.

---

## 1. Two taxonomies do not meet (needs discussion)

**[S]** The mismatch between the two taxonomies needs a discussion.

**[C]** There are actually four axes in play, and only two of them come together in §7:

| Axis | Where introduced | Values | Where used |
|---|---|---|---|
| A. Operator objective | §2.1 | network-wide content-steering observability / content-steering-driven latency troubleshooting | §2.2 (as "traffic monitoring"), App. E |
| B. Label availability (task) | §1, §3.3.1 | label propagation (seen sites) / new location identification (unseen sites) | §5.5, §7 |
| C. Answer granularity | §2.3 (end), §3.3.3 | serving region (unbounded) / also close (bounded) | §5.4, §7 |
| D. Dataset | §2.2, §3.1 | traffic-filtered / mesh-ping | mesh-ping only; traffic-filtered never evaluated |

The final recommendations (§7 takeaways) are stated on B × C. Axis A, the paper's stated
motivation, is never mentioned again after §2.

**Proposed reconciliation (for discussion).** The axes don't compete; they answer different
questions:

- **A decides which targets are scored**, i.e. the target population, and through it the
  dataset (D):
  - observability → traffic-filtered (high-volume TGs/pairs);
  - troubleshooting → mesh-ping (whole footprint, including low-volume TGs).
- **B × C decide how a prediction is judged** (the 2×2 criteria).
- Each objective then lands on a typical part of the grid:
  - **Observability.** High-traffic sites mostly already carry labels, so this is mostly
    seen sites. The check is "is this TG in the region of the interconnect that should serve
    it?", so the serving region suffices → *unbounded, seen*, on the traffic-filtered
    dataset.
  - **Troubleshooting.** Low-volume endpoints are more likely to sit at unlabelled sites, and
    the answer is the starting point of a root-cause analysis, so it needs to be close →
    *bounded*, with both seen and unseen sites, on mesh-ping.

Options:

1. **(Recommended) Keep A and map it onto B × C explicitly.** Add a small table at the end of
   §2.1 (objective → target population/dataset, label availability, answer granularity) and
   reuse it in the §7 takeaways, so each recommendation is phrased per objective. Seen/unseen
   (B) then gets introduced in §2. Today it appears only in the intro and §3.3.1, which
   matters because the intro is frozen for now.
2. Demote A to motivating examples and make B × C the paper's frame.
3. Drop one of the two objectives.

**Dependency.** Option 1 only works for observability if the traffic-filtered dataset gets
evaluated (see §6 below). Without it, observability has no result.

---

## 2. §2 must introduce the importance of the interconnect

**[S]** Agreed: §2 needs to introduce why the interconnect matters.

**[C]** Today the interconnect $X$ first appears in §3.1, and the key finding ("the
interconnect explains most of the accuracy", §4.2/§5.2) arrives with no setup in §2. What §2
should establish:

- **Traffic enters a content network at an interconnect** (PNI or settlement-free peering),
  so latency reflects the VP → X → TG path, not the VP–TG air distance. Every CBG method's
  latency-to-distance model ignores X.
- **Only the operator knows where its interconnects are.** This is an operator advantage
  academic data lacks, and it belongs next to the other advantages in the §2.2 "operators
  are well placed" paragraph.
- **The objectives depend on X.** The observability objective (§2.1) is literally "does the
  location agree with the interconnect that should serve it". §2.1 already mentions PNIs, so
  it only needs connecting.
- **Pooled datasets mix interconnect topologies.** §2.2's second reason ("different networks
  interconnect at different locations") is the natural place for the argument. The pending
  `\rednote` figure (VAN bestlines per dataset) would be its evidence.

Placement:

- **Fig. 1 (`fig:network-topology`) is never referenced anywhere.** Move it to §2 and cite it
  there. That covers both the missing reference and the missing setup.
- Keep the has-X/no-X definitions in §5.2. §2 only needs to foreshadow them.

---

## 3. Align §3–§8 with §2 (written by two people)

**[S]** Leave the intro for now; align the rest of the paper with the motivation.

**[C]** Concrete misalignments found:

- **Roadmap order.** §2's opening paragraph lists objectives → data → implementations →
  metrics. The actual order is objectives → data → metrics (§2.3) → implementations (§2.4).
- **Objective names drift.**
  - §2.1 uses "Network-wide Content-Steering Observability" and "Content-Steering Driven
    Latency troubleshooting".
  - §2.2 and App. E say "traffic monitoring" / "daily traffic monitoring".
  - §8 comment says "Traffic-monitoring vs. latency trouble-shooting".

  Pick one pair of names and use it everywhere.
- **Passive vs. active.** §2.2 sells passive measurement ("from the passive traffic logs …
  collect latency and traffic volume … without additional probing"). §3.1's mesh-ping is
  active ICMP, 5 probes/hour for weeks. Say which dataset comes from which source: mesh-ping
  is active, and the traffic weights are passive.
- **Three pointers to the traffic-filtered dataset, no content.**
  - §2.2 → App. E.
  - §3.1 → "described and evaluated in §7" (§7 never mentions it).
  - App. E: TODO.
  - The §3.1 "Mesh-ping pair filter" paragraph is a placeholder.
- **Duplicate Voronoi justification.** §2.3 and §3.3.2 both justify the nearest-site policy
  with the same `wang:leonet26` citation. Keep the argument in §2.3 and make §3.3.2 a
  one-line pointer. Also flag in §8 that the evidence is a satellite ISP's PoP assignment,
  not a content network's.
- **§2.4 Controlled implementations is a two-line stub.** The content exists in §3.2
  "Controlled comparisons" and App. D. Write §2.4 as the *why* (no public implementations,
  so differences between implementations confound comparisons; `vermeulen:iab:2025`) and
  leave the *how* in §3.2. The old commented-out version in `motivation.tex` is a good start.
- **§2.5 Related Work is a stub**, and `related-work.tex` is empty and commented out of
  `main.tex`.
- **Red text in §2.1.** The paragraph on whether a PNI serves the optimal footprint is
  marked red. Decide whether to keep it; it is orthogonal, so it can go.
- **Dangling reference.** §7 ends with "We discuss the implications for operators in
  §`sec:discuss-impl-for-operator`", but that label exists only inside a comment in
  `discussion.tex`, so it prints "??".
- **§8 Discussion is three fragments; there is no Conclusion**, and the Ethics appendix is a
  heading only. Limitations to list:
  - one MNO, US only, three networks;
  - rDNS/geofeed ground truth;
  - the interconnect X is *inferred* as the nearest one, not observed;
  - the nearest-site Voronoi assumption;
  - p5 RTT as a best case;
  - replicas are not independent;
  - IPv4 and IPv6 are treated alike.

  Candidate discussion content: the routing-distance experiment, i.e. the negative result of
  TG-nearest-PNI routing distance for annulus LTDs. Only SOI was unchanged; OCT-H got much
  worse.

---

## 4. Remove the seed concept from the paper

**[S]** Seeds were removed because they are an engineering decision (noise removal), not a
novel part of the setup. Remove the remaining mentions.

**[C]** Two remaining mentions:

- `eval-on-region-classification.tex:167`: "The cells of seeds at the periphery …" →
  "The cells of sites at the periphery …".
- `eval-on-region-classification.tex:200`, Fig. 13 caption: "the distance from the site's
  seed to the centroid of all seeds" → "the distance from the site to the centroid of its
  network's sites".

The plotted y-label (`figure_peripherality.py`, "Dist. to centroid (normalized)") is already
neutral, so no figure rerun is needed for the wording.

**One honesty point to decide.** The code still merges nearby sites before building the
Voronoi cells. as01 has 18 seeds over 20 sites, and the commented-out paragraph says 12% of
sites share a seed. "The serving region of a site is its Voronoi cell" (§3.3.2) is therefore
slightly inaccurate for those sites. Suggest one sentence or footnote in §3.3.2 or App. B,
e.g. "sites closer than a threshold are merged before the tessellation, to avoid splitting a
metro area into slivers". It would name no threshold (confidential) and not use the word
"seed". Otherwise a reproduction would get different cells.

---

## 5. Page budget

**[S]** The page budget is now the main concern. The estimates at the end of `main.tex` need
discussing.

The `main.tex` footer, as written:

```
Up to 13 pages + unlimited refs & appendices including ethics
Introduction [1.5] (2.5 - 3)
Motivation & Related Work [1.75 - 2] (3.5 - 4)
Methodology Overview [2] (3) - traffic filter
Quantitative Evaluation [1.25 - 1.5] (2) - take appendix help
Qualitative Evaluation [3 - 3.5] (3.5 - 4) - take appendix help
Overhead Analysis [0.75] (0.5) - take appendix help
SOTA (1-1.5) (1)
Discussion & Limitations (0.75-1) (1.75)
Conclusion (0.25) (0.5)
lb = 12.25, hb = 14 pages
```

**Reading of the footer.**

- The first bracket per line sums to lb = 12.25 (lower ends) and hb = 14 (upper ends), so
  those brackets are the target.
- The trailing parentheses sum to ~19 pages. They look like an earlier draft's sizes or a
  first estimate. **Open question: what are they?**
- **hb = 14 exceeds the 13-page limit**, and the budget does not count the title and
  abstract (~0.3 page). The real target is **≤ 12.7 pages of sections**, i.e. near the
  lower bound everywhere.

**[C] Measured from the current build** (scratch build, 18 pages total; positions from
heading coordinates, so ±0.1 page because floats drift):

| Section | Target | Now | Δ vs. target upper end | State |
|---|---|---|---|---|
| Title + abstract | — | 0.32 | +0.32 | abstract needs rewrite (pasted 3×) |
| §1 Intro | 1.5 | 1.53 | ≈0 | frozen for now |
| §2 Motivation + RW | 1.75–2 | 1.86 | −0.14 | §2.4 and §2.5 are stubs; interconnect (item 2) and RW will add ~0.75–1 |
| §3 Methodology | 2 | 2.87 | **+0.87** | traffic-filter paragraph still to write |
| §4 Error distance | 1.25–1.5 | 1.61 | +0.11 | |
| §5 Region classification | 3–3.5 | 5.22 | **+1.72** | Octant/SPO/VAN mechanism placeholders still to fill |
| §6 Overhead | 0.75 | 0.95 | +0.20 | |
| §7 SOTA | 1–1.5 | 1.37 | ≈0 | traffic-filtered results (if added) |
| §8 Discussion | 0.75–1 | 0.27 | −0.73 | three fragments |
| Conclusion | 0.25 | 0 | −0.25 | missing |
| **Body total** | 12.25–14 | **16.0** | | |

Today the body is ~3.3 pages over the 13-page limit. Writing the stubs (RW, §2.4, the
interconnect setup, Discussion, Conclusion, the mechanism paragraphs) adds ~1.5–2 pages.
**Total cut needed: ~4.5–5 pages.** About 2 of them must come from §5 and §3.

**Cut candidates (estimated savings):**

- **§5 (−1.7 to −2.2 needed)**
  - Collapse the per-method subsubsections of §5.2 (S-P, SOI, VAN, Octant, Spotter) into
    one has-X/no-X narrative that explains only the deviations from "has-X → correct,
    no-X → wrong" (the earlier §5 rule: best tier only, no per-method subsections). ~−0.8.
  - Merge Fig. 9 (unbounded outcome bars) into Fig. 12 (bounded outcome bars). The bounded
    bar already shows correct/wrong per pixel band, so the unbounded one is redundant.
    ~−0.3.
  - Move the Spotter three-panel `figure*` (Figs. 11–13) and most of the case study to the
    appendix, keeping one sentence per property. ~−0.45.
  - Fold Table 3 (per-site shares) into the UpSet text, or move it to the appendix. ~−0.25.
  - Tighten the seen/unseen mechanism paragraph; the LTD hold-out figure goes to the
    appendix if made. ~−0.15.
- **§3 (−0.9 needed)**
  - Move the MTL/EST formula and weighting detail to App. D (already marked red in the
    text). ~−0.3.
  - Compress the HEALPix pixel and pixel-distance paragraphs. Their justification already
    lives in §2.3, and the granularity table is in App. C. ~−0.2.
  - Fig. 1 moves to §2 (item 2). Net 0 for the paper, −0.3 for §3.
  - Compress the dataset paragraph and the greedy-fold footnote. ~−0.15.
- **§4 (−0.1 to −0.35)**: keep either the CDF or the percentile table in Fig. 3, not both
  full width. Each carries the same information.
- **§6 (−0.2)**: drop the geometric-centroid dashed-box discussion from the body (it is in
  App. D) and shorten the contention caveat.
- **Abstract (−0.15)**: the rewrite will be shorter than the current triple paste.

Five full-width floats (`figure*`/`table*`) are in the body. Each costs ~0.3–0.45 page, so
they are the main lever.

**To decide together:**

- Where the traffic-filtered results go (body §7 vs. App. E). This is tied to item 1.
- Whether §5 adopts the deviations-only structure.
- What the trailing parentheses in the footer mean.

---

## 6. Other review comments [C] (not yet discussed)

**Completeness**

- **Abstract** (`main.tex:146`): the paragraph is pasted three times and truncated
  ("tral question …"). It is the same text as the intro's first paragraph and states no
  findings.
- **Traffic-filtered dataset**: never evaluated (see items 1 and 3). Either add the results
  or remove the objective-to-dataset pairing.
- **RQ2 mechanism gaps.**
  - Octant is a sketch ending in "We don't understand when Octant gets wrong yet"
    (`eval-on-region-classification.tex:98`). Input for it:
    `notes/2026-10-07-shared-failures-octant-mechanism.md`.
  - The SPO case study and the VAN examples are placeholders.
  - "42% (how?)" in Shared successes is open.
- **§2.2's central claim has no evidence.** "Pooled academic datasets don't transfer" rests
  on two `\rednote`s (VAN bestlines per dataset; a targets-per-network table), and needs at
  least one of them.
- **Empty references.**
  - `\cite{}`/`\ref{}`: intro 2, motivation 2, methodology 3, §5 1.
  - ~8 empty `Fig.~\ref{}` in the §3.2 LTD/MTL/EST paragraphs.
  - ~57 `\rednote`/`\citeneeded`, most of them "calibrate data".

**Consistency** (most derived numbers were recomputed and agree; these don't)

- **SPO-only cohort.** §5.3 says 8% of TGs; §5.4 says "TGs that only SPO classifies
  correctly (11% of all TGs)". The 11% is probably "SPO but not OCT-H" (Fig. 11 compares
  that pair); say so.
- **"Most exceptions come from three sites"** (`eval-on-region-classification.tex:27`),
  then 2 + 1 + 2 = 5 sites are listed.
- **"SPO falls from 64% to 26% … below the S-P baseline, by 23 pp".** This reads as a 23 pp
  drop. The drop is 38 pp; 23 pp is the gap to S-P.
- **Hardware.** The testbed is an 8-core VM (`methodology.tex:84`), but §6 and the intro
  extrapolate to a 32-core machine.
- **Cost statistic.** §6 argues the *mean* sets the batch budget; Fig. 15 and Table 6 use the
  *median*. OCT-H's runtime under unseen sites (2.3 s vs. 5.2 s seen) is unexplained.
- **SPO never lands in its own pixel.** If SPO's argmax grid is coarser than, or misaligned
  with, the HEALPix pixel, part of its bounded collapse is a resolution artifact. State the
  grid resolution relative to the pixel.
- **Unsupported claim.** §3.2 says the disk-inclusion filter cuts failures "without
  impacting the accuracy", with nothing behind it, and VAN still leaves 22% unanswered.
- **No uncertainty in §4–§5 rankings.** The site-clustered bootstrap found an effective n of
  ~66–99 sites, with OCT-H/SOI/S-P often tied. §7's "tie unless ahead in every network" rule
  helps, but §4/§5 still say "ranks second/third". Add site-bootstrap CIs to Table 1 and
  Table 5.
- **Confidentiality.** App. C lists pixel widths in km per HEALPix level. Together with the
  "≤ 2 pixels" bound, this may let a reader bracket the level we use. Check against the
  "pixels never translated to km" rule.

**Smaller**

- Fig. 2 is captioned "Benchmark framework", but the text uses it as the three-phase
  pipeline.
- In §3.2, "bestline is constrained to be at least as steep as the speed of Internet" sits
  after the SOI sentence but is about VAN.
- §4.2: "69~$\times median d_\mathrm{geo}$ at median" is garbled, and the $\rho = -1.00$ for
  C3 (2% of TGs) is not meaningful.
- Typos: "tot he", "prbabilistic", "server the traffic", "presense", "delibrate",
  "constributing", "accuray", "may also encounters", "capability of identify".
- `\citeneeded`: UN/LOCODE, BGP/ingress stability, IP block reallocation.

---

## Next steps (proposed order)

1. Decide item 1 (taxonomy) and the traffic-filtered placement. Both drive §2, §7 and the
   budget.
2. Restructure §5 (deviations-only) and apply the §3 cuts. This frees the ~2.5 pages needed.
3. Rewrite §2: interconnect setup with Fig. 1, the objective table, aligned names, §2.4, and
   Related Work.
4. Seed wording fix (item 4) and the small consistency fixes.
5. Discussion and Conclusion; then the abstract, once the frame is settled.
