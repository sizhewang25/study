# Paper Leftovers — Lessons

## 2026-11-12

- A runtime quoted in the text can come from a different benchmark root than the figure next to
  it: §6 was updated from `v2-notrace` while §7 kept the traced `pareto.csv` values. Check every
  runtime against `check-timing` and the figure's source root, not against another section.
- `\textcolor{red}{[TODO …]}` and `\blue{TODO …}` escape a `\rednote` grep; sweep the PDF text for
  `[TODO`, `[Note:`, `[cite:` and `[?]` as well.
