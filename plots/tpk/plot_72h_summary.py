#!/usr/bin/env python3
"""
plot_72h_summary.py
===================
Summary figure at the 72h timepoint (actual: ~71h).

Panel A — Cell death (killing fold-change vs 0h)
  4 groups × Mock vs TCR-NFAT T cells
  Individual well dots + mean ± SEM bars

Panel B — NFAT activation by spatial zone
  TCR-NFAT wells only; 3 zones stacked: inside / peritumoral / distal
  Shows spatial distribution of T-cell activation

Panel C — Scatter: NFAT inside (x) vs cell death (y) at 72h
  Per well, TCR-NFAT wells only; colour by group

Outputs
-------
summary_72h.png / summary_72h.pdf
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import ttest_ind

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

TARGET_H = 71.0
TOL_H    = 3.0

NFAT_COLS = {"c06", "c07", "c08", "c09"}
MOCK_COLS  = {"c02", "c03", "c04", "c05"}

GROUP_ORDER = ["BLM_wt", "BLM_gp100", "MM231_wt", "MM231_ROPN1"]
GROUP_COLOR = {
    "BLM_wt":     "#999999",
    "BLM_gp100":  "#E63946",
    "MM231_wt":   "#457B9D",
    "MM231_ROPN1":"#2A9D8F",
}
GROUP_LABEL = {
    "BLM_wt":     "BLM-wt",
    "BLM_gp100":  "BLM-gp100",
    "MM231_wt":   "MM231-wt",
    "MM231_ROPN1":"MM231-ROPN1",
}

ZONE_COLORS = {
    "inside":      "#2D6A4F",
    "peritumoral": "#74C69D",
    "distal":      "#D8F3DC",
}

# ── helpers ────────────────────────────────────────────────────────────────────

def pos_col(pos: str) -> str:
    m = re.search(r"c(\d+)", pos)
    return f"c{int(m.group(1)):02d}" if m else ""

def treatment(pos: str) -> str:
    c = pos_col(pos)
    if c in NFAT_COLS: return "TCR-NFAT"
    if c in MOCK_COLS:  return "Mock"
    return "other"

def sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"

def add_sig_bracket(ax, x1, x2, y, p, dy=0.04, fontsize=8):
    h = dy * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.0, color="#333")
    ax.text((x1+x2)/2, y+h, sig_stars(p),
            ha="center", va="bottom", fontsize=fontsize, color="#333")

# ── data loading ───────────────────────────────────────────────────────────────

def load_data():
    death = pd.read_csv(ADIR / "tumor_death_metrics.csv")
    nfat  = pd.read_csv(ADIR / "nfat_activation_metrics.csv")

    # Killing fold-change
    b0 = (death[death["hours"] < 1]
          .groupby("position")["death_sum_per_0h_area"]
          .mean().rename("b0"))
    death = death.join(b0, on="position")
    death["killing_fc"]  = death["death_sum_per_0h_area"] / death["b0"]
    death["treatment"]   = death["position"].apply(treatment)

    # Filter to 72h window
    d72 = death[abs(death["hours"] - TARGET_H) <= TOL_H].copy()
    n72 = nfat[abs(nfat["hours"]   - TARGET_H) <= TOL_H].copy()
    n72["treatment"] = n72["position"].apply(treatment)

    return d72, n72

# ── Panel A: cell death bar plot ───────────────────────────────────────────────

def panel_A(ax, d72: pd.DataFrame):
    n_grp = len(GROUP_ORDER)
    x = np.arange(n_grp)
    w = 0.38
    offsets = {"Mock": -w/2, "TCR-NFAT": w/2}
    alpha   = {"Mock": 0.40, "TCR-NFAT": 0.90}
    hatch   = {"Mock": "//", "TCR-NFAT": ""}

    y_max = 0.0
    treat_data = {}   # {treat: {grp: vals}}

    for treat in ("Mock", "TCR-NFAT"):
        treat_data[treat] = {}
        sub = d72[d72["treatment"] == treat]
        for i, grp in enumerate(GROUP_ORDER):
            vals = sub[sub["row_group"] == grp]["killing_fc"].dropna().values
            treat_data[treat][grp] = vals
            mn = vals.mean() if len(vals) else 0
            sem = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0
            color = GROUP_COLOR[grp]

            ax.bar(x[i] + offsets[treat], mn, w,
                   color=color, alpha=alpha[treat], hatch=hatch[treat],
                   edgecolor="white", linewidth=0.6, zorder=3,
                   label=treat if i == 0 else "_")
            ax.errorbar(x[i] + offsets[treat], mn, yerr=sem,
                        fmt="none", color="#222", capsize=3, lw=1.2, zorder=4)
            # Jitter dots
            jitter = np.random.default_rng(42).uniform(-0.08, 0.08, len(vals))
            ax.scatter(x[i] + offsets[treat] + jitter, vals,
                       color=color, s=18, zorder=5, alpha=0.85,
                       edgecolors="white", linewidths=0.4)
            y_max = max(y_max, mn + sem + 2)

    # Significance brackets (Mock vs TCR-NFAT per group)
    ax.set_ylim(0, y_max * 1.25)
    for i, grp in enumerate(GROUP_ORDER):
        mv = treat_data["Mock"][grp]
        tv = treat_data["TCR-NFAT"][grp]
        if len(mv) >= 2 and len(tv) >= 2:
            _, p = ttest_ind(mv, tv, equal_var=False)
            y_bracket = max(mv.mean(), tv.mean()) + mv.std()/np.sqrt(len(mv)) + 1.0
            add_sig_bracket(ax, x[i]-w/2, x[i]+w/2,
                            y_bracket, p, dy=0.03, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUP_ORDER],
                       rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Cell death\n(fold-change vs 0 h)", fontsize=9)
    ax.set_title("A  Cell death at ~72 h", fontsize=10, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

    legend_elems = [
        plt.Rectangle((0,0),1,1, color="#888", alpha=0.9, label="TCR-NFAT T cells"),
        plt.Rectangle((0,0),1,1, color="#888", alpha=0.4, hatch="//", label="Mock T cells"),
    ]
    ax.legend(handles=legend_elems, fontsize=8, frameon=False, loc="upper left")

# ── Panel B: NFAT zonal bar ────────────────────────────────────────────────────

def panel_B(ax, n72: pd.DataFrame):
    sub = n72[n72["treatment"] == "TCR-NFAT"].copy()
    zones   = ["inside", "peritumoral", "distal"]
    zcols   = [f"nfat_act_sum_{z}" for z in zones]
    zlabels = ["Inside tumour", "Peritumoral (200 px)", "Distal"]

    x = np.arange(len(GROUP_ORDER))
    bottoms = np.zeros(len(GROUP_ORDER))

    for zcol, zlbl, zone in zip(zcols, zlabels, zones):
        means, sems = [], []
        for grp in GROUP_ORDER:
            vals = sub[sub["row_group"] == grp][zcol].dropna().values
            means.append(vals.mean() if len(vals) else 0)
            sems.append(vals.std(ddof=1)/np.sqrt(len(vals)) if len(vals)>1 else 0)
        means = np.array(means)
        sems  = np.array(sems)

        ax.bar(x, means, 0.55,
               bottom=bottoms,
               color=ZONE_COLORS[zone],
               edgecolor="white", linewidth=0.5,
               label=zlbl, zorder=3)
        # Error bar on top of each zone segment (approximate; on means only)
        if zone == "inside":
            ax.errorbar(x, means, yerr=sems,
                        fmt="none", color="#333", capsize=3, lw=1.0, zorder=5)
        bottoms += means

    ax.set_xticks(x)
    ax.set_xticklabels([GROUP_LABEL[g] for g in GROUP_ORDER],
                       rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("NFAT activation\n(Σ px·ADU)", fontsize=9)
    ax.set_title("B  NFAT activation by zone at ~72 h\n(TCR-NFAT wells)",
                 fontsize=10, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right",
              title="Zone", title_fontsize=7.5)

# ── Panel C: NFAT vs killing scatter ──────────────────────────────────────────

def panel_C(ax, d72: pd.DataFrame, n72: pd.DataFrame):
    from scipy.stats import pearsonr

    # Merge on position
    n_sub = n72[n72["treatment"] == "TCR-NFAT"][
        ["position", "row_group", "nfat_act_sum_inside"]].copy()
    d_sub = d72[d72["treatment"] == "TCR-NFAT"][
        ["position", "row_group", "killing_fc"]].copy()
    merged = n_sub.merge(d_sub, on=["position", "row_group"])

    for grp in GROUP_ORDER:
        g = merged[merged["row_group"] == grp]
        if g.empty:
            continue
        ax.scatter(g["nfat_act_sum_inside"], g["killing_fc"],
                   color=GROUP_COLOR[grp], s=55, alpha=0.85, zorder=4,
                   edgecolors="white", linewidths=0.5,
                   label=GROUP_LABEL[grp])

    # Overall Pearson r
    xy = merged[["nfat_act_sum_inside", "killing_fc"]].dropna()
    if len(xy) >= 4 and xy.iloc[:,0].std() > 0 and xy.iloc[:,1].std() > 0:
        r, p = pearsonr(xy.iloc[:,0], xy.iloc[:,1])
        stars = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
        # Regression line
        m_coef = np.polyfit(xy.iloc[:,0], xy.iloc[:,1], 1)
        xs = np.linspace(xy.iloc[:,0].min(), xy.iloc[:,0].max(), 100)
        ax.plot(xs, np.polyval(m_coef, xs), color="#555", lw=1.2,
                ls="--", zorder=3, alpha=0.8)
        ax.text(0.97, 0.05, f"r = {r:.2f}{stars}\nn = {len(xy)}",
                ha="right", va="bottom", transform=ax.transAxes,
                fontsize=8.5, color="#333")

    ax.set_xlabel("NFAT activation inside tumour\n(Σ px·ADU)", fontsize=9)
    ax.set_ylabel("Cell death\n(fold-change vs 0 h)", fontsize=9)
    ax.set_title("C  NFAT vs cell death at ~72 h", fontsize=10, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

# ── main ───────────────────────────────────────────────────────────────────────

def main():
    np.random.seed(0)
    d72, n72 = load_data()

    fig = plt.figure(figsize=(14, 5))
    gs  = fig.add_gridspec(1, 3, wspace=0.42, left=0.06, right=0.97,
                           top=0.88, bottom=0.22)
    ax_A = fig.add_subplot(gs[0])
    ax_B = fig.add_subplot(gs[1])
    ax_C = fig.add_subplot(gs[2])

    panel_A(ax_A, d72)
    panel_B(ax_B, n72)
    panel_C(ax_C, d72, n72)

    fig.suptitle("72 h summary  ·  260605 BLM/MM231 × HD2595-NFAT T cells",
                 fontsize=11, fontweight="bold", y=0.98)

    fname = "summary_72h"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=180, bbox_inches="tight")
        print(f"Saved {fname}.{ext}")
    plt.close(fig)

if __name__ == "__main__":
    main()
