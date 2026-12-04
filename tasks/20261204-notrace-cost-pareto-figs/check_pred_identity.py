"""Check that a re-timed run predicts exactly what its traced reference did.

    .venv/bin/python tasks/20261204-notrace-cost-pareto-figs/check_pred_identity.py RUN_ID \
        [--ref outputs/benchmark/v2] [--new outputs/benchmark/v2-notrace]

For every (slice, combo) targets.parquet under the reference run, compares the
re-timed copy on every column except the per-stage timing and memory channels
(`*_ms`, `*_{alloc,heap,rss}_peak_bytes`), with exact equality after sorting
by target_id. Nested columns (per-VP LTD predictions, MTL participants)
are compared too. Prints one line per combo; exits 1 on any difference or
missing file.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

TIMING = re.compile(r"(_ms|_(alloc|heap|rss)_peak_bytes)$")


def _canon(df: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in df.columns if not TIMING.search(c)]
    out = df[keep].sort_values("target_id", kind="stable").reset_index(drop=True)
    # Nested list/struct cells become numpy arrays of dicts; repr makes them
    # comparable while keeping every value (floats print round-trip exact).
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: repr(v.tolist()) if hasattr(v, "tolist") else v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--ref", default="outputs/benchmark/v2")
    ap.add_argument("--new", default="outputs/benchmark/v2-notrace")
    a = ap.parse_args()

    ref_files = sorted(Path(a.ref, a.run_id).glob("*/*/*/*/targets.parquet"))
    if not ref_files:
        print(f"no reference targets.parquet under {a.ref}/{a.run_id}", file=sys.stderr)
        return 1
    bad = 0
    for rf in ref_files:
        rel = rf.relative_to(Path(a.ref, a.run_id))
        nf = Path(a.new, a.run_id, rel)
        tag = f"{rel.parts[2]}/{rel.parts[3]}"
        if not nf.exists():
            print(f"MISSING  {tag}")
            bad += 1
            continue
        r, n = _canon(pd.read_parquet(rf)), _canon(pd.read_parquet(nf))
        if list(r.columns) != list(n.columns) or len(r) != len(n):
            print(f"DIFF     {tag}: shape/columns {r.shape} vs {n.shape}")
            bad += 1
            continue
        diff_cols = [c for c in r.columns if not r[c].equals(n[c])]
        if diff_cols:
            print(f"DIFF     {tag}: {len(r)} TGs, columns differ: {diff_cols}")
            bad += 1
        else:
            print(f"OK       {tag}: {len(r)} TGs")
    print(f"{len(ref_files) - bad}/{len(ref_files)} combos identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
