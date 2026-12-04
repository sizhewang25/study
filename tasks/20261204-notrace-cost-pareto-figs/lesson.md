# Paper cost and Pareto figures from timings taken without tracemalloc: Lessons

## 2026-12-04

- **v5 commands silently fall back to the traced runs.** Their default `--outputs-root` is `outputs/benchmark/v2`, and the group configs did not override it. So the Dec 1 paper build replaced a correct cost figure with an inflated one, and only a `TracedTimingWarning` was printed. Any figure that quotes runtimes needs its outputs root pinned in the group config, and `check-timing` has to check that same root.
- **A copy in `figs/` is not proof of the source.** Compare its numbers against the `.json` or `.csv` it was built from before trusting it. Here the inflated cost figure gave itself away through its SOI median, about 23 ms on the plot against 3.8 ms in the text.
