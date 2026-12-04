"""Export the traffic-observation (TF) aggregates the paper needs, as JSON plus a sheet.

    python -m scripts.analysis.v5.tf_export [--group pro-tf] [--out FILE]

Run on the TF machine after `create_tf_artifacts.sh` (it is that script's last
step). Reads only artifacts the script already built:

  _cross/classify/<group>/outcome_bars.unbounded.pooled.healpix-128.csv
      accuracy, unanswered share, single-/two-VP shares, single-VP agreement with S-P
  _cross/pareto/<group>/pareto.csv, pareto.datasets.csv
      Fig. pareto (b): accuracy, worst/best network, runtime p25/p50/p75, frontier
  <run>/classify/healpix-128/shortest_ping_tgs.parquet + <run>/pni-gap/*/sp_pni_cells_tgs.csv
      the has-X share

Writes `<analysis-root>/_cross/paper/<group>/tf_export.{json,txt}` and prints the
sheet (the .txt) to read off the screen. Aggregates only: shares, accuracies and runtimes.
No TG or site counts, IDs, IPs or coordinates are exported.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from scripts.analysis.v5.modules import cost as K
from scripts.analysis.v5.modules.labels import group_members, load_group
from scripts.analysis.v5.modules.loso_delta import attach_has_x
from scripts.analysis.v5.modules.paths import DEFAULT_ANALYSIS_ROOT, REPO_ROOT, resolve_run

#: Table 3's row order, with the paper's labels (OCT-H is drawn as "OCT").
METHODS = {
    "octant_cbg_hull": "OCT",
    "spotter_cbg": "SPO",
    "million_scale_cbg": "SOI",
    "shortest_ping": "S-P",
    "vanilla_cbg": "VAN",
}
SP = "shortest_ping"
GRID = "healpix-128"

app = typer.Typer(add_completion=False)


def _pct(x) -> float | None:
    return None if x is None or pd.isna(x) else round(100 * float(x), 1)


def _ms(x) -> float | None:
    return None if x is None or pd.isna(x) else round(float(x), 3)


def _git() -> dict:
    def g(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "--short", "HEAD"), "dirty": bool(g("status", "--porcelain", "-uno"))}


def _cpu() -> dict:
    out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
    kv = dict(re.findall(r"^([^:]+):\s*(.+)$", out, flags=re.M))
    return {k: kv.get(k) for k in ("Thread(s) per core", "Core(s) per socket", "Socket(s)", "CPU(s)")}


def _network(label: str, run_id: str) -> str:
    m = re.search(r"AS-[A-Z]", str(label))
    return m.group(0) if m else run_id


def _bench_root(group: dict) -> str:
    a = group.get("analysis") or {}
    return (a.get("plot-pareto") or {}).get("outputs-root") or "outputs/benchmark/v2"


def _run(rid: str, bench_root: str):
    """The run under the re-timed root, else the default one (predictions are identical)."""
    try:
        return resolve_run(rid, Path(bench_root))
    except Exception:
        return resolve_run(rid)


def _pool_dir(cross: Path, kind: str, group_id: str) -> Path:
    """`_cross/<kind>/<group>/`, or `<group>.seen/` for a group with roles (pro-paper)."""
    for name in (group_id, f"{group_id}.seen"):
        if (cross / kind / name).is_dir():
            return cross / kind / name
    raise FileNotFoundError(f"no {cross / kind / group_id}: run create_tf_artifacts.sh first")


def collect(group_id: str, analysis_root: Path) -> dict:
    group = load_group(group_id)
    runs = group_members(group, "seen")
    bench_root = _bench_root(group)
    cross = analysis_root / "_cross"

    bars = pd.read_csv(_pool_dir(cross, "classify", group_id) / f"outcome_bars.unbounded.pooled.{GRID}.csv")
    bars = bars.set_index("method")
    pareto = pd.read_csv(_pool_dir(cross, "pareto", group_id) / "pareto.csv")
    pareto = pareto[(pareto.regime == "seen") & (pareto.metric == "cell")].set_index("method")
    per_net = pd.read_csv(_pool_dir(cross, "pareto", group_id) / "pareto.datasets.csv")
    per_net = per_net[(per_net.regime == "seen") & (per_net.metric == "cell")]

    methods = {}
    for m, label in METHODS.items():
        b = bars.loc[m] if m in bars.index else None
        p = pareto.loc[m] if m in pareto.index else None
        nets = per_net[per_net.method == m]
        methods[label] = {
            "acc_pct": _pct(b["accuracy_cell_correct"]) if b is not None else None,
            "unanswered_pct": _pct(b["share_n_cell_unanswered"]) if b is not None else None,
            "agree_sp_1vp_pct": _pct(b.get("agree_sp_1vp")) if b is not None else None,
            "pareto": None if p is None else {
                "acc_pct": _pct(p["acc"]),
                "acc_min_pct": _pct(p["acc_min"]),
                "acc_max_pct": _pct(p["acc_max"]),
                "runtime_p25_ms": _ms(p["runtime_p25_ms"]),
                "runtime_p50_ms": _ms(p["runtime_p50_ms"]),
                "runtime_p75_ms": _ms(p["runtime_p75_ms"]),
                "on_frontier": bool(p["on_frontier"]),
            },
            "acc_by_network_pct": {
                _network(r.dataset, r.run_id): _pct(r.acc) for r in nets.itertuples(index=False)
            },
        }

    # has-X share, pooled over the runs (TG-weighted, as the accuracies are).
    flags = []
    for rid in runs:
        run = _run(rid, bench_root)
        p = run.analysis_dir("classify", root=analysis_root) / GRID / f"{SP}_tgs.parquet"
        t, src = attach_has_x(pd.read_parquet(p, columns=["tg_id"]), run, analysis_root)
        if src is None or t.has_x.isna().any():
            raise FileNotFoundError(f"{rid}: no sp_pni_cells_tgs.csv; run report-sp-pni-cells first")
        flags.append(t.has_x.to_numpy())
    has_x = np.concatenate(flags)
    sp = bars.loc[SP]

    traced = {}
    for rid in runs:
        try:
            traced[rid] = bool(K.traced_timing_combos(resolve_run(rid, Path(bench_root))))
        except Exception as e:  # a run absent under this root
            traced[rid] = f"unreadable: {type(e).__name__}"

    return {
        "stamp": {
            "group": group_id,
            "runs": runs,
            "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "git": _git(),
            "bench_root": bench_root,
            "runtimes_traced": traced,
            "cpu": _cpu(),
        },
        "pooled": {
            "has_x_share_pct": round(100 * float((has_x == "has-X").mean()), 1),
            "single_vp_share_pct": _pct(sp.get("single_vp_rate")),
            "two_vp_share_pct": _pct(sp.get("two_vp_rate")),
        },
        "methods": methods,
    }


def _f(x, w=6, d=1) -> str:
    return f"{'-':>{w}}" if x is None else f"{x:>{w}.{d}f}"


def sheet(d: dict) -> str:
    s, lines = d["stamp"], []
    lines.append(f"TF export  {s['created_utc']}  commit {s['git']['commit']}"
                 f"{' (dirty)' if s['git']['dirty'] else ''}  root {s['bench_root']}")
    lines.append(f"runs {', '.join(s['runs'])}  traced {s['runtimes_traced']}")
    c = s["cpu"]
    lines.append(f"cpu threads/core {c.get('Thread(s) per core')}  cores/socket {c.get('Core(s) per socket')}"
                 f"  sockets {c.get('Socket(s)')}")
    p = d["pooled"]
    pc = lambda x: "-" if x is None else f"{x}%"  # noqa: E731
    lines.append(f"has-X {pc(p['has_x_share_pct'])}   1-VP {pc(p['single_vp_share_pct'])}   "
                 f"2-VP {pc(p['two_vp_share_pct'])}")
    nets = sorted({n for m in d["methods"].values() for n in m["acc_by_network_pct"]})
    head = (f"{'':4} {'acc':>6} {'unans':>6} {'1vp=SP':>6} " + " ".join(f"{n:>6}" for n in nets)
            + f" {'rt25':>9} {'rt50':>9} {'rt75':>9} front")
    lines.append(head)
    for label, m in d["methods"].items():
        pa = m["pareto"] or {}
        row = (f"{label:4} {_f(m['acc_pct'])} {_f(m['unanswered_pct'])} {_f(m['agree_sp_1vp_pct'])} "
               + " ".join(_f(m["acc_by_network_pct"].get(n)) for n in nets)
               + f" {_f(pa.get('runtime_p25_ms'), 9, 2)} {_f(pa.get('runtime_p50_ms'), 9, 2)}"
               f" {_f(pa.get('runtime_p75_ms'), 9, 2)} {'  *' if pa.get('on_frontier') else '   '}")
        lines.append(row)
    lines.append("acc/unans/1vp=SP/networks in %, runtimes in ms per TG; * = on the Pareto frontier")
    return "\n".join(lines)


@app.command()
def main(
    group: str = typer.Option("pro-tf", help="Group file under configs/groups/."),
    analysis_root: Path = typer.Option(DEFAULT_ANALYSIS_ROOT, help="Where v5 wrote the artifacts."),
    out: Path = typer.Option(None, help="JSON path; default <analysis-root>/_cross/paper/<group>/tf_export.json."),
) -> None:
    d = collect(group, analysis_root)
    out = out or analysis_root / "_cross" / "paper" / group / "tf_export.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2))
    text = sheet(d)
    out.with_suffix(".txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {out} and {out.with_suffix('.txt').name}")


if __name__ == "__main__":
    app()
