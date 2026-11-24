"""The paper's numbers that `report-paper` does not print, in one JSON per group.

A one-off for the current draft of cbg-benchmark-paper, not a reusable module:
every key below is a sentence of the paper (blue `\\new{}` numbers), grouped by
the paper's current section names. It reads only artifacts the two artifact
scripts build, and it computes nothing a figure already shows except the
ratios, differences and shares the text derives from them.

    python -m scripts.analysis.v5.paper_stats --group pro-paper   # mesh: §1, §6-§8, App. D
    python -m scripts.analysis.v5.paper_stats --group pro-tf      # TF: App. E, §8 TF, §1

Writes `_cross/paper/<group>/paper_stats.json`. Each entry is
`{"paper": <as the paper writes it>, "value": <unrounded>, "source": <artifact>}`;
an entry whose artifact is missing has `"paper": "--"` and says why. The
numbers `report-paper` already prints (its `paper_numbers*.md`) are not
repeated here; between the two, every blue number in the draft has a source.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import typer

from scripts.analysis.v5.modules import cross
from scripts.analysis.v5.modules.labels import group_members, load_group
from scripts.analysis.v5.modules.paths import DEFAULT_ANALYSIS_ROOT, DEFAULT_OUTPUTS_ROOT, resolve_run
from scripts.analysis.v5.paper import fmt

SP, SOI, VAN, OCTH, OCTS, SPO = (
    "shortest_ping", "million_scale_cbg", "vanilla_cbg", "octant_cbg_hull", "octant_cbg_spl", "spotter_cbg")
LABEL = {SP: "S-P", SOI: "SOI", VAN: "VAN", OCTH: "OCT-H", OCTS: "OCT-S", SPO: "SPO"}

S1 = "§1 Introduction (key findings)"
S61 = "§6.1 Quantitative vs. Qualitative Metrics"
S64 = "§6.4 CBG on has-X TGs"
S65 = "§6.5 CBG on no-X TGs"
S7 = "§7 Evaluation on Inference Overhead"
S8 = "§8 State-of-the-Art Methods under an Operator's Criteria"
SD = "Appendix D CBG Implementation Details"
SE = "Appendix E Evaluation on Traffic-filtered Datasets"

app = typer.Typer(add_completion=False)


class Stats:
    """`sections[section][key] = {paper, value, source}`, in insertion order."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.sections: dict[str, dict[str, dict]] = {}

    def put(self, section: str, key: str, value, paper: str, source: str) -> None:
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        if isinstance(value, float) and math.isnan(value):
            value = None
        self.sections.setdefault(section, {})[key] = {"paper": paper, "value": value, "source": source}

    def missing(self, section: str, key: str, why: str) -> None:
        self.sections.setdefault(section, {})[key] = {"paper": fmt.UNDEFINED, "value": None, "source": why}

    def rel(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


def _dir(root: Path, kind: str, run_ids: list[str]) -> Path:
    """The pooled directory `--group` gives `run_ids` (`_cross/<kind>/<group>[.<role>]/`)."""
    return root / "_cross" / kind / cross.cross_name(run_ids)


def _ratio(a, b):
    return a / b if a is not None and b not in (None, 0) else float("nan")


def _orders(x) -> str:
    """How the text names a ratio of decades."""
    k = math.log10(x)
    return f"{k:.1f} orders of magnitude ({fmt.times(x)})"


# ---- mesh (pro-paper) ---------------------------------------------------------------------


def _err_cdf(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).set_index("method")


def mesh(st: Stats, group: dict, outputs_root: Path) -> None:
    root, seen, unseen = st.root, group_members(group, "seen"), group_members(group, "unseen")
    both = seen + unseen

    # -- §1 and §6.1: pooled accuracy and the error-distance ratios ------------------------
    bars_p = _dir(root, "classify", seen) / "outcome_bars.unbounded.pooled.healpix-128.csv"
    bars = pd.read_csv(bars_p).set_index("method")
    acc = bars["share_n_cell_correct"] * 100
    st.put(S1, "OCT-H accuracy, mesh, seen sites", acc[OCTH], fmt.pct(acc[OCTH]), st.rel(bars_p))
    st.put(S1, "S-P (the baseline) accuracy, mesh, seen sites", acc[SP], fmt.pct(acc[SP]), st.rel(bars_p))

    ecdf_p = _dir(root, "classify", seen) / "error_cdf.pooled.norm.cut.csv"
    e = _err_cdf(ecdf_p)
    q = "pred_dist_to_tg_norm_e3_p{}"
    src = st.rel(ecdf_p)
    for p, text in ((50, "median"), (25, "p25"), (75, "p75")):
        r = e.loc[SP, q.format(p)] / e.loc[OCTH, q.format(p)]
        st.put(S61, f"OCT-H error smaller than S-P's at the {text} (S-P / OCT-H)", r, fmt.times(r), src)
    for m in (SPO, VAN):
        r = e.loc[m, q.format(50)] / e.loc[SP, q.format(50)]
        st.put(S61, f"{LABEL[m]} median error over S-P's", r, fmt.times(r), src)
    answered = e.loc[VAN, "n_plotted"] / e.loc[VAN, "n_tgs"] * 100
    st.put(S61, "VAN's CDF stops at (answered share, the p-number)", answered, f"p{fmt.pct(answered, sign=False)}", src)
    st.put(S61, "VAN unanswered share", 100 - answered, fmt.pct(100 - answered), src)

    # -- §6.4 / §6.5: regions, disks kept, steps and headings -----------------------------
    xs_p = _dir(root, "x-side-regions", seen) / "x_side_regions.json"
    xs = json.loads(xs_p.read_text())
    mr_p = _dir(root, "mtl-replay", both) / "mtl_replay.report.json"
    mr = json.loads(mr_p.read_text())["by_regime_variant_side"]["seen"]
    xsrc, msrc = st.rel(xs_p), st.rel(mr_p)
    err = lambda m, side: xs["error_over_D"][LABEL[m]][side]["p50"]   # noqa: E731
    area = lambda m, side: xs["area_over_D2"][LABEL[m]][side]["p50"]  # noqa: E731
    inside = lambda m, side: xs["tg_inside_pct"][LABEL[m]][side]      # noqa: E731
    bins = lambda m, side: mr[m][side]["participant_bins_pct"]        # noqa: E731

    st.put(S64, "SOI keeps a single disk, has-X", bins(SOI, "has-X")["1"], fmt.pct(bins(SOI, "has-X")["1"]), msrc)
    for m in (OCTH, OCTS):
        st.put(S64, f"{LABEL[m]} intersection excludes the TG, has-X", 100 - inside(m, "has-X"),
               fmt.pct(100 - inside(m, "has-X")), xsrc)
    for other in (VAN, SOI):
        lo = min(_ratio(area(other, "has-X"), area(m, "has-X")) for m in (OCTH, OCTS))
        hi = max(_ratio(area(other, "has-X"), area(m, "has-X")) for m in (OCTH, OCTS))
        st.put(S64, f"OCT intersections smaller than {LABEL[other]}'s, has-X (median area ratio, both OCT)",
               [lo, hi], f"{math.log10(lo):.1f}–{math.log10(hi):.1f} orders of magnitude", xsrc)
    for m in (OCTH, OCTS):
        r = _ratio(err(SP, "has-X"), err(m, "has-X"))
        st.put(S64, f"{LABEL[m]} median error smaller than S-P's, has-X (S-P / {LABEL[m]})", r, fmt.times(r), xsrc)
    van_ge3 = bins(VAN, "has-X").get(">=3")
    st.put(S64, "VAN keeps three or more disks, has-X", van_ge3, f"at least {fmt.pct(van_ge3)}", msrc)
    van_unans = 100 - xs["answered_pct"]["VAN"]["has-X"]
    st.put(S64, "VAN intersection empty (unanswered), has-X", van_unans, fmt.pct(van_unans), xsrc)
    r = _ratio(err(SPO, "has-X"), err(SP, "has-X"))
    st.put(S64, "SPO median error over S-P's, has-X", r, fmt.times(r), xsrc)

    st.put(S65, "SOI intersection contains the TG, no-X", inside(SOI, "no-X"),
           "every" if inside(SOI, "no-X") >= 99.95 else fmt.pct(inside(SOI, "no-X")), xsrc)
    st.put(S65, "VAN intersection contains the TG, no-X", inside(VAN, "no-X"), fmt.pct(inside(VAN, "no-X")), xsrc)
    r = _ratio(area(SOI, "no-X"), area(SOI, "has-X"))
    st.put(S65, "SOI median intersection, no-X over has-X", r, fmt.times(r), xsrc)
    r = _ratio(area(VAN, "no-X"), area(SOI, "no-X"))
    st.put(S65, "VAN median intersection over SOI's, no-X", r, f"{r:.2f} (about a quarter at 0.25)", xsrc)
    soi12 = bins(SOI, "no-X").get("1", 0) + bins(SOI, "no-X").get("2", 0)
    st.put(S65, "SOI keeps one or two disks, no-X", soi12, fmt.pct(soi12), msrc)

    sh_p = _dir(root, "step-heading", seen) / "step_heading.json"
    sh = json.loads(sh_p.read_text())["by_method"]
    ssrc = st.rel(sh_p)
    for m in (SOI, VAN, OCTH, OCTS, SPO):
        r = sh[LABEL[m]]["step_median_ci"][0]
        st.put(S65, f"{LABEL[m]} median r", r, fmt.dp(r, 2), ssrc)
    gc, gw = sh["VAN"]["gap_closed_median_correct_vs_wrong"]
    st.put(S65, "VAN correct answers close this share of the gap (median)", gc * 100, fmt.pct(gc * 100), ssrc)
    st.put(S65, "VAN wrong answers close this share of the gap (median)", gw * 100, fmt.pct(gw * 100), ssrc)
    th = sh["SPO"]["heading_median_ci_deg"][0]
    st.put(S65, "SPO median theta", th, f"{fmt.dp(th, 0)}°", ssrc)
    # Correct vs wrong headings are not in step_heading.json: recompute from its loader.
    from scripts.analysis.v5.modules import figure_step_heading as SH

    df = SH.load([resolve_run(r, outputs_root) for r in seen], analysis_root=root)
    hsrc = "figure_step_heading.load (classify + sp_pni_cells per run)"
    for m in (OCTH, OCTS):
        g = df[df.term == LABEL[m]]
        ok = g.cell_label.eq("correct")
        for name, sel in (("correct", ok), ("wrong", ~ok)):
            v = float(g.heading[sel].median())
            st.put(S65, f"{LABEL[m]} median theta of {name} answers", v, f"{fmt.dp(v, 0)}°", hsrc)

    # -- §7: overhead ---------------------------------------------------------------------
    cost_dir = _dir(root, "cost", seen)
    box_p, ext_p = cost_dir / "cost_box.pooled.heap.csv", cost_dir / "cost_box.pooled.heap.extrapolation.csv"
    box = pd.read_csv(box_p)
    pipe = box[box.stage == "pipeline"].set_index(["method", "channel"])
    ext = pd.read_csv(ext_p)
    ext = ext[ext.scope == "all"].set_index("method")
    bsrc, esrc = st.rel(box_p), st.rel(ext_p)
    rt = lambda m, s: pipe.loc[(m, "runtime"), s]          # noqa: E731
    heap = lambda m, s: pipe.loc[(m, "memory_heap"), s]    # noqa: E731
    light = (SOI, VAN, SPO)
    r = _ratio(rt(OCTH, "p50"), rt(SOI, "p50"))
    st.put(S7, "Runtime span across the CBG methods (OCT-H / SOI median)", r, _orders(r), bsrc)
    st.put(S7, "SOI, VAN, SPO median runtime per TG", [rt(m, "p50") for m in light],
           ", ".join(fmt.runtime(rt(m, "p50")) for m in light), bsrc)
    st.put(S7, "Slowest TG of SOI, VAN, SPO", max(rt(m, "max") for m in light),
           fmt.runtime(max(rt(m, "max") for m in light)), bsrc)
    st.put(S7, "OCT-H median / p95 runtime per TG", [rt(OCTH, "p50"), rt(OCTH, "p95")],
           f"{fmt.runtime(rt(OCTH, 'p50'))} / {fmt.runtime(rt(OCTH, 'p95'))}", bsrc)
    st.put(S7, "OCT-H MTL share of mean runtime", ext.loc[OCTH, "mtl_share_of_mean"] * 100,
           fmt.pct(ext.loc[OCTH, "mtl_share_of_mean"] * 100), esrc)
    st.put(S7, "SOI, VAN, SPO largest peak heap", max(heap(m, "max") for m in light),
           f"{max(heap(m, 'max') for m in light):.2f} MB", bsrc)
    st.put(S7, "OCT-H median peak heap", heap(OCTH, "p50"), f"{heap(OCTH, 'p50'):.0f} MB", bsrc)
    geo = "octant_cbg_hull_geo"
    st.put(S7, "OCT-H with geometric-centroid EST: median peak heap", heap(geo, "p50"),
           f"{heap(geo, 'p50'):.1f} MB", bsrc)
    st.put(S7, "OCT-H median runtime, original -> geometric-centroid EST", [rt(OCTH, "p50"), rt(geo, "p50")],
           f"{fmt.runtime(rt(OCTH, 'p50'))} -> {fmt.runtime(rt(geo, 'p50'))}", bsrc)
    st.put(S7, "OCT-H mean runtime and mean / median", [rt(OCTH, "mean"), ext.loc[OCTH, "mean_over_p50"]],
           f"{fmt.runtime(rt(OCTH, 'mean'))}, {fmt.times(ext.loc[OCTH, 'mean_over_p50'])}", esrc)
    for m in (SOI, VAN, SPO, OCTH):
        ch = ext.loc[m, "core_hours"]
        st.put(S7, f"1M IPs: core-hours with {LABEL[m]}", ch, f"{ch:.1f}" if ch < 10 else f"{ch:,.0f}", esrc)
    wall = max(ext.loc[m, "wall_minutes"] for m in light)
    st.put(S7, "1M IPs on 32 cores: SOI, VAN, SPO finish within (slowest)", wall, f"{wall:.0f} minutes", esrc)
    st.put(S7, "1M IPs on 32 cores: OCT-H wall clock", ext.loc[OCTH, "wall_days"],
           f"{ext.loc[OCTH, 'wall_days']:.1f} days", esrc)
    st.put(S7, "Interactive: SOI, VAN, SPO p95 (slowest)", max(rt(m, "p95") for m in light),
           fmt.runtime(max(rt(m, "p95") for m in light)), bsrc)
    st.put(S7, "Interactive: OCT-H p95", rt(OCTH, "p95"), fmt.runtime(rt(OCTH, "p95")), bsrc)
    gb = 32 * max(heap(m, "max") for m in (SOI, VAN, SPO, OCTH)) / 1024
    st.put(S7, "32 workers at the largest peak heap", gb, f"{gb:.1f} GB", bsrc)

    # -- §8: SOTA ---------------------------------------------------------------------------
    pa_dir = _dir(root, "pareto", both)
    pa_p, pairs_p, ds_p = pa_dir / "pareto.csv", pa_dir / "pareto.pairs.csv", pa_dir / "pareto.datasets.csv"
    pa = pd.read_csv(pa_p).set_index(["regime", "metric", "method"])
    pairs = pd.read_csv(pairs_p)
    ds = pd.read_csv(ds_p)
    psrc = st.rel(pa_p)
    cell = lambda reg, m, col: pa.loc[(reg, "cell", m), col]  # noqa: E731
    st.put(S8, "Daily budget: SOI, VAN, SPO refresh 1M IPs within (32 cores)", wall, f"{wall:.0f} minutes", esrc)
    st.put(S8, "Weekly budget: OCT-H needs (32 cores)", ext.loc[OCTH, "wall_days"],
           f"{ext.loc[OCTH, 'wall_days']:.1f} days", esrc)
    st.put(S8, "Widest accuracy spread across networks (SPO, unseen sites)", cell("unseen", SPO, "spread_pp"),
           f"{fmt.pp(cell('unseen', SPO, 'spread_pp'))} ({fmt.rng(cell('unseen', SPO, 'acc_min') * 100, cell('unseen', SPO, 'acc_max') * 100, lambda v: fmt.pct(v, sign=False))}%)",
           psrc)
    fr = [m for m in (SOI, VAN, OCTH, OCTS, SPO) if bool(cell("seen", m, "on_frontier"))]
    span = max(cell("seen", m, "runtime_p50_ms") for m in fr) / min(cell("seen", m, "runtime_p50_ms") for m in fr)
    st.put(S8, "Seen sites: runtime span of the frontier", span, _orders(span), psrc)
    for reg in ("seen", "unseen"):
        beats = [LABEL[b] for b in (SOI, VAN, OCTH, OCTS, SPO)
                 if bool(pairs[(pairs.regime == reg) & (pairs.metric == "cell") & (pairs.a == SP)
                               & (pairs.b == b)]["consistent"].iloc[0])
                 and cell(reg, b, "acc") > cell(reg, SP, "acc")]
        st.put(S8, f"{reg.capitalize()} sites: methods ahead of S-P in every network", beats, ", ".join(beats),
               st.rel(pairs_p))
    soi_w = ds[(ds.regime == "seen") & (ds.metric == "cell") & (ds.method == SOI)].set_index("run_id").acc
    sp_w = ds[(ds.regime == "seen") & (ds.metric == "cell") & (ds.method == SP)].set_index("run_id").acc
    n = int((soi_w > sp_w).sum())
    st.put(S8, "Seen sites: networks where SOI beats S-P", n, f"{n} of {len(soi_w)}", st.rel(ds_p))
    for reg, a, b, what in (("seen", OCTH, SPO, "OCT-H over SPO"), ("unseen", OCTS, SPO, "OCT-S over SPO"),
                            ("unseen", OCTH, SPO, "OCT-H over SPO")):
        r = _ratio(cell(reg, a, "runtime_p50_ms"), cell(reg, b, "runtime_p50_ms"))
        st.put(S8, f"{reg.capitalize()} sites: median runtime, {what}", r, fmt.times(r), psrc)
    d = (cell("seen", OCTH, "acc") - cell("seen", SPO, "acc")) * 100
    st.put(S8, "Seen sites: OCT-H accuracy over SPO's", d, fmt.pp(d), psrc)
    for m in (SP, SOI, VAN, OCTH, OCTS, SPO):
        a_s, a_u = cell("seen", m, "acc") * 100, cell("unseen", m, "acc") * 100
        st.put(S8, f"{LABEL[m]} accuracy seen -> unseen (drop)", [a_s, a_u, a_u - a_s],
               f"{fmt.pct(a_s)} -> {fmt.pct(a_u)} ({fmt.pp(a_u - a_s, signed=True)})", psrc)
        if m != SP:
            st.put(S8, f"{LABEL[m]} median runtime seen / unseen",
                   [cell("seen", m, "runtime_p50_ms"), cell("unseen", m, "runtime_p50_ms")],
                   f"{fmt.runtime(cell('seen', m, 'runtime_p50_ms'))} / {fmt.runtime(cell('unseen', m, 'runtime_p50_ms'))}",
                   psrc)

    # -- Appendix D: EST cost ---------------------------------------------------------------
    vt_p = _dir(root, "variant-delta", both) / "variant_delta.timing.csv"
    vt = pd.read_csv(vt_p).set_index(["original", "regime"])
    for m in (OCTH, OCTS):
        for reg in ("seen", "unseen"):
            r = vt.loc[(m, reg), "ctr_p50_ratio"]
            st.put(SD, f"{LABEL[m]} EST phase cheaper with the geometric centroid ({reg}, median ratio)", r,
                   f"{r:,.0f}{fmt.TIMES}", st.rel(vt_p))


# ---- traffic-filtered (pro-tf) --------------------------------------------------------------


def tf(st: Stats, group: dict, outputs_root: Path, mesh_group: str) -> None:
    from scripts.analysis.v5.modules.loso_delta import attach_has_x

    root, seen = st.root, group_members(group, "seen")
    bars_p = _dir(root, "classify", seen) / "outcome_bars.unbounded.pooled.healpix-128.csv"
    ecdf_p = _dir(root, "classify", seen) / "error_cdf.pooled.norm.cut.csv"
    bars, e = pd.read_csv(bars_p).set_index("method"), _err_cdf(ecdf_p)
    acc = bars["share_n_cell_correct"] * 100
    unans = bars["share_n_cell_unanswered"] * 100
    med = e["pred_dist_to_tg_norm_e3_p50"]
    bsrc, esrc = st.rel(bars_p), st.rel(ecdf_p)

    # The mesh side of every comparison, if this machine also holds the pro-paper artifacts.
    mesh_seen = group_members(load_group(mesh_group), "seen")
    previous = cross.active_group()
    cross.use_group(load_group(mesh_group))
    try:
        m_bars_p = _dir(root, "classify", mesh_seen) / "outcome_bars.unbounded.pooled.healpix-128.csv"
        m_ecdf_p = _dir(root, "classify", mesh_seen) / "error_cdf.pooled.norm.cut.csv"
        m_pa_p = _dir(root, "pareto", group_members(load_group(mesh_group))) / "pareto.csv"
    finally:
        cross.use_group(previous)
    m_acc = (pd.read_csv(m_bars_p).set_index("method")["share_n_cell_correct"] * 100) if m_bars_p.exists() else None
    m_med = _err_cdf(m_ecdf_p)["pred_dist_to_tg_norm_e3_p50"] if m_ecdf_p.exists() else None
    no_mesh = f"mesh artifact absent on this machine ({mesh_group}); take it from the pro-paper paper_stats.json"

    st.put(S1, "S-P accuracy, traffic-filtered", acc[SP], fmt.pct(acc[SP]), bsrc)

    for m in (SP, SOI, VAN, OCTH, OCTS, SPO):
        st.put(SE, f"{LABEL[m]} accuracy", acc[m], fmt.pct(acc[m]), bsrc)
    st.put(SE, "VAN unanswered", unans[VAN], fmt.pct(unans[VAN]), bsrc)
    if m_acc is not None:
        st.put(SE, "S-P accuracy on the mesh (for the comparison)", m_acc[SP], fmt.pct(m_acc[SP]), st.rel(m_bars_p))
    else:
        st.missing(SE, "S-P accuracy on the mesh (for the comparison)", no_mesh)
    st.put(SE, "S-P median error, traffic-filtered (x1e-3)", med[SP], fmt.e3(med[SP]), esrc)
    if m_med is not None:
        r = _ratio(m_med[SP], med[SP])
        st.put(SE, "S-P median error falls by (mesh / TF)", [m_med[SP], r],
               f"{fmt.times(r)}, from {fmt.e3(m_med[SP])}", st.rel(m_ecdf_p))
    else:
        st.missing(SE, "S-P median error falls by (mesh / TF)", no_mesh)
    st.put(SE, "OCT-H median error, traffic-filtered (x1e-3)", med[OCTH], fmt.e3(med[OCTH]), esrc)
    r = _ratio(med[SP], med[OCTH])
    st.put(SE, "OCT-H median error smaller than S-P's (S-P / OCT-H)", r, fmt.times(r), esrc)
    r = _ratio(med[SPO], med[SP])
    st.put(SE, "SPO median error over S-P's", r, fmt.times(r), esrc)

    # has-X share and VP counts per TG: classify (n_obs) + each run's sp_pni_cells.
    frames = []
    for rid in seen:
        run = resolve_run(rid, outputs_root)
        p = run.analysis_dir("classify", root=root) / "healpix-128" / f"{SP}_tgs.parquet"
        t = pd.read_parquet(p, columns=["tg_id", "n_obs"])
        t, src = attach_has_x(t, run, root)
        frames.append(t.assign(run_id=rid, has_x_src=src))
    tg = pd.concat(frames, ignore_index=True)
    hsrc = "<run>/classify/healpix-128/shortest_ping_tgs.parquet (n_obs) + <run>/pni-gap/*/sp_pni_cells_tgs.csv"
    if tg.has_x.isna().any():
        st.missing(SE, "has-X share of the traffic-filtered TGs", "a run lacks sp_pni_cells_tgs.csv: run report-sp-pni-cells")
    else:
        hx = float((tg.has_x == "has-X").mean() * 100)
        st.put(SE, "has-X share of the traffic-filtered TGs", hx, fmt.pct(hx), hsrc)
        nmax = int(tg.loc[tg.has_x == "no-X", "n_obs"].max())
        st.put(SE, "Most VPs kept by any no-X TG", nmax, str(nmax), hsrc)
    for k in (1, 2):
        s = float((tg.n_obs == k).mean() * 100)
        st.put(SE, f"TGs keeping exactly {k} VP{'s' if k > 1 else ''}", s, fmt.pct(s), hsrc)

    # §8: the traffic-filtered run-in and the table row.
    pa_p = _dir(root, "pareto", seen) / "pareto.csv"
    pairs_p = pa_p.with_name("pareto.pairs.csv")
    pa = pd.read_csv(pa_p).set_index(["regime", "metric", "method"])
    pairs = pd.read_csv(pairs_p)
    for m in (SP, SOI, OCTH):
        a = pa.loc[("seen", "cell", m), "acc"] * 100
        st.put(S8, f"Traffic-filtered: {LABEL[m]} accuracy", a, fmt.pct(a), st.rel(pa_p))
    for m in (SOI, OCTH):
        row = pairs[(pairs.regime == "seen") & (pairs.metric == "cell") & (pairs.a == SP) & (pairs.b == m)]
        ahead = bool(row["consistent"].iloc[0]) and pa.loc[("seen", "cell", m), "acc"] > pa.loc[("seen", "cell", SP), "acc"]
        st.put(S8, f"Traffic-filtered: {LABEL[m]} ahead of S-P in every network", ahead,
               "yes" if ahead else "no (a tie with S-P)", st.rel(pairs_p))
    if m_pa_p.exists():
        mp = pd.read_csv(m_pa_p).set_index(["regime", "metric", "method"])
        rs = [mp.loc[("seen", "cell", m), "runtime_p50_ms"] / pa.loc[("seen", "cell", m), "runtime_p50_ms"]
              for m in (SOI, VAN, OCTH, OCTS, SPO)]
        st.put(S8, "Traffic-filtered: median runtime drops by (mesh / TF, range over CBG methods)", rs,
               fmt.rng(min(rs), max(rs), fmt.num1, fmt.TIMES), st.rel(m_pa_p))
    else:
        st.missing(S8, "Traffic-filtered: median runtime drops by (mesh / TF, range over CBG methods)", no_mesh)


# ---- entry point ------------------------------------------------------------------------------


@app.command()
def main(
    group: str = typer.Option(..., "--group", help="pro-paper (mesh) or pro-tf (traffic-filtered)."),
    analysis_root: Path = typer.Option(DEFAULT_ANALYSIS_ROOT, help="Where v5 wrote the artifacts."),
    outputs_root: Path = typer.Option(DEFAULT_OUTPUTS_ROOT, help="Benchmark output root."),
    mesh_group: str = typer.Option("pro-paper", help="The mesh group the TF numbers compare against."),
) -> None:
    """Write `_cross/paper/<group>/paper_stats.json`: the paper's numbers report-paper does not print."""
    g = load_group(group)
    cross.use_group(g)
    st = Stats(analysis_root)
    roles = set((g.get("runs") or {}))
    if "unseen" in roles:
        mesh(st, g, outputs_root)
    else:
        tf(st, g, outputs_root, mesh_group)
    out = analysis_root / "_cross" / "paper" / g["group_id"] / "paper_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "group": g["group_id"],
        "about": "Numbers in the paper's text that report-paper's paper_numbers*.md does not print, "
                 "by paper section. paper = as the paper writes it; value = unrounded; source = artifact "
                 "under the analysis root.",
        "sections": st.sections,
    }
    out.write_text(json.dumps(body, indent=2, ensure_ascii=False, default=float) + "\n")
    n = sum(len(v) for v in st.sections.values())
    typer.echo(f"wrote {out} ({n} numbers in {len(st.sections)} sections)")


if __name__ == "__main__":
    app()
