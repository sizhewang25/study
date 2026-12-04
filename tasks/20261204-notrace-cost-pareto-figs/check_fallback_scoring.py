"""Show that FALLBACK rows are scored as unanswered, not correct. Read-only, screen only.

    .venv/bin/python tasks/20261204-notrace-cost-pareto-figs/check_fallback_scoring.py \
        [--group pro-tf] [--method vanilla_cbg] [--analysis-root outputs/analysis/v5]

Per run and pooled, for one method:
  * FALLBACK rows by their raw per-TG `cell_label` (the parquet labels a FALLBACK
    row by its shortest-ping coordinate, so raw "correct" can appear there);
  * accuracy three ways: raw `cell_label == correct`, the scoring rule
    (`correct` AND status SUCCESS), and classify's accuracy.csv;
  * pooled, the group's pareto.csv value.
PASS when accuracy.csv and pareto.csv equal the scoring rule, and
n_cell_unanswered == n_failed. Writes nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.analysis.v5.modules.labels import group_members, load_group  # noqa: E402
from scripts.analysis.v5.modules.status import solved_mask  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="pro-tf")
    ap.add_argument("--method", default="vanilla_cbg")
    ap.add_argument("--analysis-root", default="outputs/analysis/v5")
    a = ap.parse_args()
    root = Path(a.analysis_root)
    runs = group_members(load_group(a.group), "seen")

    ok, n_all, raw_all, rule_all = True, 0, 0, 0
    print(f"{a.group} / {a.method}")
    for run in runs:
        d = root / run / "classify" / "healpix-128"
        df = pd.read_parquet(d / f"{a.method}_tgs.parquet")
        acc = pd.read_csv(d / "accuracy.csv").set_index("method").loc[a.method]
        fb = df["status"].astype(str) == "FALLBACK"
        raw = (df["cell_label"] == "correct")
        rule = raw & solved_mask(df)
        n = len(df)
        n_all, raw_all, rule_all = n_all + n, raw_all + raw.sum(), rule_all + rule.sum()
        fb_labels = df.loc[fb, "cell_label"].value_counts().to_dict()
        csv_acc = float(acc["accuracy_cell_correct"])
        run_ok = (abs(csv_acc - rule.mean()) < 5e-5  # accuracy.csv rounds to 4 dp
                  and int(acc["n_cell_unanswered"]) == int(acc["n_failed"])
                  and int(acc["n_cell_correct"]) == int(rule.sum()))
        ok &= run_ok
        print(f"  {run:20s} FALLBACK {fb.sum():4d}/{n} ({fb.mean():5.1%}), raw labels {fb_labels}")
        print(f"  {'':20s} acc raw {raw.mean():6.2%} | rule {rule.mean():6.2%} | accuracy.csv {csv_acc:6.2%}"
              f" | unanswered {int(acc['n_cell_unanswered'])} = failed {int(acc['n_failed'])}"
              f"  -> {'PASS' if run_ok else 'FAIL'}")

    pooled_rule, pooled_raw = rule_all / n_all, raw_all / n_all
    print(f"  pooled: raw {pooled_raw:6.2%} | rule {pooled_rule:6.2%}  (difference = FALLBACK credited)")
    pareto = sorted((root / "_cross" / "pareto").glob(f"{a.group}*/pareto.csv"))
    for p in pareto:
        pa = pd.read_csv(p)
        row = pa[(pa.method == a.method) & (pa.metric == "cell") & (pa.regime == "seen")]
        if len(row):
            v = float(row["acc"].iloc[0])
            p_ok = abs(v - pooled_rule) < 1e-9
            ok &= p_ok
            print(f"  {p.parent.name}/pareto.csv acc {v:6.2%}  -> {'PASS' if p_ok else 'FAIL'}")
    if not pareto:
        print("  (no pareto.csv for this group yet)")
    print("ALL PASS: FALLBACK is scored as unanswered" if ok else "FAIL: see the rows above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
