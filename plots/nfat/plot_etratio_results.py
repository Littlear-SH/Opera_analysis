#!/usr/bin/env python3
"""
Result figures for 260717 BLMgp100 ET ratio SH.

Uses well_metadata.annotate() to map wells → (tcell_type, condition, E:T).
Killing is read from SYTOX (death_sum_per_0h_area), NOT tumour area
(area is unreliable: saturation + confluence + only-T false positives).

Panels
------
A  Tumour killing vs E:T ratio (TCR only)      — dose response
B  Killing: mock vs TCR (E:T 10:1, matched)    — antigen-specific effect
C  NFAT activation vs E:T ratio (TCR only)      — inside-tumour signal
D  T-cell number over time by condition
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

import sys as _sys
_REPO = Path(__file__).resolve().parent.parent.parent
_sys.path.insert(0, str(_REPO / "metadata"))
from well_metadata_etratio import annotate

# Experiment directory holding analysis_output/ — override with --exp-dir
DEFAULT_EXP = (_REPO.parent.parent / "cell line NFAT"
               / "260717 BLMgp100 ET ratio SH")
BASE   = DEFAULT_EXP
A      = BASE / "analysis_output"
OUTDIR = BASE / "Figure"

# Wells flagged in the montage QC (debris / fibre / bubble in the DAPI/NFAT
# channel) — dropped from T-cell count / migration / infiltration analysis.
BAD_WELLS = {"r02c11", "r03c03", "r03c11", "r03c05"}


def load(csv: str, drop_bad: bool = False) -> pd.DataFrame:
    df = annotate(pd.read_csv(A / csv))
    if drop_bad:
        df = df[~df["position"].isin(BAD_WELLS)]
    return df

# E:T conditions with tumour, in dose order; colour = ratio
ET_ORDER = ["E:T 10:1", "E:T 15:1", "E:T 20:1", "E:T 20:1 (20k)"]
ET_COLOR = {
    "E:T 10:1":       "#457B9D",
    "E:T 15:1":       "#2A9D8F",
    "E:T 20:1":       "#E9C46A",
    "E:T 20:1 (20k)": "#E76F51",
}
MARK = {"E:T 10:1": "o", "E:T 15:1": "s", "E:T 20:1": "^", "E:T 20:1 (20k)": "D"}


def summarise(df, value):
    """mean ± SEM of `value` per timepoint."""
    recs = []
    for h, g in df.groupby("hours"):
        v = g[value].dropna()
        recs.append({"hours": h,
                     "mean": v.mean() if len(v) else np.nan,
                     "sem":  float(scipy_sem(v)) if len(v) > 1 else 0.0})
    return pd.DataFrame(recs).sort_values("hours")


def line(ax, s, color, marker, label, ls="-", lw=2.0):
    if s.empty or s["mean"].isna().all():
        return
    x, y, e = s["hours"].values, s["mean"].values, s["sem"].values
    m = ~np.isnan(y)
    ax.plot(x[m], y[m], color=color, marker=marker, ms=5, lw=lw, ls=ls, label=label)
    ax.fill_between(x[m], (y - e)[m], (y + e)[m], color=color, alpha=0.13)


def mock_control(ax, df, value):
    """Faint grey reference line = mock pooled across E:T (control baseline)."""
    sub = df[(df["tcell_type"] == "mock") & (df["has_tumor"])]
    s = summarise(sub, value)
    if s.empty:
        return
    x, y = s["hours"].values, s["mean"].values
    m = ~np.isnan(y)
    ax.plot(x[m], y[m], color="#9aa0a6", lw=1.4, ls=":", marker="",
            label="Mock (control)", zorder=1)



def _finish(fig, ax, title, ylabel, fname, legend_title="E:T"):
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (h)"); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False,
              title=legend_title, title_fontsize=8 if legend_title else None)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = OUTDIR / f"{fname}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


def fig_by_et(df, value, ttype, title, ylabel, fname,
              mock_ctrl=False, hline=None):
    """One standalone figure: metric vs time, TCR split by E:T ratio."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sub_all = df[(df["tcell_type"] == ttype) & (df["has_tumor"])]
    for cond in ET_ORDER:
        sub = sub_all[sub_all["condition"] == cond]
        line(ax, summarise(sub, value), ET_COLOR[cond], MARK[cond], cond)
    if mock_ctrl:
        mock_control(ax, df, value)
    if hline is not None:
        ax.axhline(hline, color="#999", lw=0.9, ls="--", zorder=0)
    _finish(fig, ax, title, ylabel, fname)


def fig_bars_by_et(df, value, ttype, title, ylabel, fname, hline=None):
    """
    Grouped bar chart: x = timepoint, bars within each timepoint = E:T ratio.
    Error bars are SEM across wells.
    """
    sub_all = df[(df["tcell_type"] == ttype) & (df["has_tumor"])]
    hours = sorted(sub_all["hours"].unique())
    # nominal labels (imaged ~every 24 h)
    labels = [f"{round(h/24)*24:.0f}" for h in hours]

    n = len(ET_ORDER)
    width = 0.8 / n
    x = np.arange(len(hours))

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, cond in enumerate(ET_ORDER):
        s = summarise(sub_all[sub_all["condition"] == cond], value).set_index("hours")
        means = [s.loc[h, "mean"] if h in s.index else np.nan for h in hours]
        errs  = [s.loc[h, "sem"]  if h in s.index else 0.0    for h in hours]
        ax.bar(x + (i - (n - 1) / 2) * width, means, width * 0.92,
               yerr=errs, capsize=2.5,
               color=ET_COLOR[cond], edgecolor="#333", linewidth=0.4,
               error_kw=dict(lw=0.8, ecolor="#555"), label=cond)
    if hline is not None:
        ax.axhline(hline, color="#999", lw=0.9, ls="--", zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (h)"); ax.set_ylabel(ylabel)
    ax.legend(fontsize=8, frameon=False, title="E:T", title_fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = OUTDIR / f"{fname}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


def fig_excess_timecourse(death):
    """Excess killing (TCR − Mock) over time, per E:T. Mock = subtracted control."""
    g = (death.groupby(["tcell_type", "condition", "hours"])["death_sum_per_0h_area"]
              .agg(["mean", "sem"]).reset_index())
    fig, ax = plt.subplots(figsize=(6, 4))
    endpoint = {}
    for cond in ET_ORDER:
        tcr  = g[(g["tcell_type"] == "tcr")  & (g["condition"] == cond)].set_index("hours")
        mock = g[(g["tcell_type"] == "mock") & (g["condition"] == cond)].set_index("hours")
        hrs  = sorted(set(tcr.index) & set(mock.index))
        diff = np.array([tcr.loc[h, "mean"] - mock.loc[h, "mean"] for h in hrs])
        err  = np.array([np.hypot(tcr.loc[h, "sem"], mock.loc[h, "sem"]) for h in hrs])
        ax.plot(hrs, diff, color=ET_COLOR[cond], marker=MARK[cond], ms=5, lw=2.0, label=cond)
        ax.fill_between(hrs, diff - err, diff + err, color=ET_COLOR[cond], alpha=0.13)
        endpoint[cond] = diff[-1]
    ax.axhline(0, color="#999", lw=0.9, ls="--", zorder=0)
    _finish(fig, ax, "Excess killing over time (TCR − Mock)",
            "Excess SYTOX death (TCR − Mock)", "etratio_excess_killing_timecourse")
    return endpoint


def fig_excess_endpoint(endpoint):
    """Endpoint (~96 h) excess killing vs E:T, bar chart."""
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [endpoint[c] for c in ET_ORDER]
    ax.bar(range(len(ET_ORDER)), vals,
           color=[ET_COLOR[c] for c in ET_ORDER], edgecolor="#333", linewidth=0.6)
    ax.set_xticks(range(len(ET_ORDER)))
    ax.set_xticklabels(ET_ORDER, rotation=20, ha="right", fontsize=8)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("Endpoint (≈96 h) excess killing", fontsize=10, fontweight="bold")
    ax.set_ylabel("Excess SYTOX death (TCR − Mock)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = OUTDIR / f"etratio_excess_killing_endpoint.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


def main():
    death = load("tumor_death_metrics.csv")
    res   = load("tcell_residence_metrics.csv", drop_bad=True)
    nfat  = load("nfat_activation_metrics.csv")

    # ── one standalone figure per metric ──────────────────────────────────────
    fig_by_et(death, "death_sum_per_0h_area", "tcr",
              "Tumour killing vs E:T ratio (TCR)",
              "SYTOX death / 0h tumour area",
              "etratio_killing")

    fig_by_et(nfat, "nfat_act_sum_inside", "tcr",
              "NFAT activation vs E:T ratio (TCR)",
              "NFAT+ signal inside tumour (sum)",
              "etratio_nfat")

    fig_by_et(res, "inside_fraction", "tcr",
              "Infiltration — inside fraction (TCR)",
              "Fraction of T cells inside tumour",
              "etratio_infiltration_fraction")

    fig_by_et(res, "inside_count", "tcr",
              "Infiltration — T cells inside (TCR)",
              "T-cell count inside tumour",
              "etratio_infiltration_count")

    fig_by_et(res, "inside_density", "tcr",
              "Infiltration — T-cell density inside tumour (TCR)",
              "T-cell density inside tumour",
              "etratio_infiltration_density")

    fig_by_et(res, "total_count", "tcr",
              "T-cell number over time (TCR)",
              "T-cell count (total)",
              "etratio_tcell_number")

    mig = load("tcell_migration_metrics.csv", drop_bad=True)
    fig_by_et(mig, "density_ratio", "tcr",
              "Directed migration — density ratio (TCR)",
              "Density ratio (toward / away)",
              "etratio_migration_density_ratio", hline=1.0)

    # ── same metrics as grouped bars: x = timepoint, bars = E:T ───────────────
    BARS = [
        (death, "death_sum_per_0h_area", "Tumour killing by timepoint (TCR)",
         "SYTOX death / 0h tumour area", "etratio_bar_killing", None),
        (nfat,  "nfat_act_sum_inside", "NFAT activation by timepoint (TCR)",
         "NFAT+ signal inside tumour (sum)", "etratio_bar_nfat", None),
        (res,   "inside_fraction", "Infiltration — inside fraction by timepoint (TCR)",
         "Fraction of T cells inside tumour", "etratio_bar_infiltration_fraction", None),
        (res,   "inside_count", "Infiltration — T cells inside by timepoint (TCR)",
         "T-cell count inside tumour", "etratio_bar_infiltration_count", None),
        (res,   "inside_density", "Infiltration — density inside tumour by timepoint (TCR)",
         "T-cell density inside tumour", "etratio_bar_infiltration_density", None),
        (res,   "total_count", "T-cell number by timepoint (TCR)",
         "T-cell count (total)", "etratio_bar_tcell_number", None),
        (mig,   "density_ratio", "Directed migration by timepoint (TCR)",
         "Density ratio (toward / away)", "etratio_bar_migration_density_ratio", 1.0),
    ]
    for df_, value, title, ylabel, fname, hline in BARS:
        fig_bars_by_et(df_, value, "tcr", title, ylabel, fname, hline=hline)

    # ── excess killing (mock = subtracted control) ────────────────────────────
    d_tum = death[death["has_tumor"]]
    endpoint = fig_excess_timecourse(d_tum)
    fig_excess_endpoint(endpoint)


def _configure(exp_dir=None):
    """Point the script at an experiment directory."""
    global BASE, A, OUTDIR
    if exp_dir:
        BASE = Path(exp_dir).expanduser().resolve()
    A      = BASE / "analysis_output"
    OUTDIR = BASE / "Figure"
    OUTDIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp-dir", default=None,
                    help="Experiment dir containing analysis_output/ "
                         "(default: 260717 BLMgp100 ET ratio SH)")
    args = ap.parse_args()
    _configure(args.exp_dir)
    main()
