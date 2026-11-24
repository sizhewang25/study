# Paper Leftovers — Plan

## Background

A full read of `cbg-benchmark-paper` on 2026-11-12 found leftover parts: numbers that disagree
between sections, unwritten sections, missing citations and small text glitches. This task
tracks them until the draft has no red marks and its numbers agree.

## Context

- Paper repo: `/home/nuwinslab/workspace/atnt/cbg-benchmark-paper` (`main`, pushed to the
  `overleaf` remote, which syncs to the Overleaf project). Build: `latexmk -outdir=outputs main.tex`
  (latexmkrc). The paper is 20 pages and builds with no undefined refs.
- Markers: `\rednote{}` ([Note: …]), `\citeneeded{}` ([cite: …]), `\new{}` / `newtext` (blue),
  `\blue{TODO …}`, empty `\cite{}`.
- **Runtimes.** Every benchmark run before 2026-11-07 was timed under tracemalloc (3–7× slow).
  `check-timing` reports all six `pro-as0X-{mesh,loso}` runs as traced. Untraced reruns exist only
  for the three meshes, in `outputs/benchmark/v2-notrace`: SOI 3.8 ms, VAN 12 ms, SPO 44 ms,
  OCT-H 1.3 s p50 (mean 4.7 s), 1M IPs on 32 cores 1.7 days. §6 and the intro quote these.
  §7 still quotes the traced values from `_cross/pareto/pro-paper/pareto.csv`.
- Framework commands: `plot-pareto --group pro-paper`, `plot-cost-box --group pro-paper`,
  `check-timing --run-id …`.

## Goals

1. Every runtime in the intro, §6, §7, Table 4 and Figs. 14–15 comes from untraced runs, and the
   sections agree.
2. No `[TODO]`, `[Note: …]`, `[cite: …]` or empty `\cite{}` left in the PDF.
3. Discussion (§8) and the Appendix D case studies are written; the template appendices (Ethics,
   Open Science, GenAI) are filled in.
4. The text glitches below are fixed, with no semicolon style.

## Approach

- Quick text fixes first (no data needed): the intro TODO, the Motivation fragment, `\textsf{}`
  numbers, semicolons, the §2/§3.2 glitches, the SPO EST wording.
- §7 seen-site runtimes from the notrace mesh numbers now. Unseen-site and traffic-filtered
  runtimes after an untraced LOSO / TF rerun and a fresh `plot-pareto`.
- Citations: the user supplies sources; one source per method across intro and §2.2.
- Content (Discussion, case studies, Appendix C details) with the user, section by section.

## Caveats

- Accuracy numbers are not affected by the tracing; only runtimes are.
- Pro-as sizes are confidential: %, ρ and ratios only, no absolute TG/site counts, no km/ms data
  values (physics examples like "100 km ≈ 1 ms" are not data).
- Overleaf edits arrive via the GitHub sync branch (`overleaf-YYYY-MM-DD-HHMM`); fetch and merge
  before pushing. `references.bib` has been rewritten from Overleaf once already.
- Commit only on request; the framework's `notes/` belong to another session.
