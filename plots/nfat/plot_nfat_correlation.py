#!/usr/bin/env python3
"""
plot_nfat_correlation.py
========================
Cross-metric correlation analysis for the 4-signal NFAT experiment.

Biological questions
--------------------
1. Does NFAT activation (inside tumour) predict tumour killing?
2. Are activated T cells the ones that infiltrated?
3. Is spatial selectivity of NFAT linked to better migration?
4. How do all 4 metrics evolve together on the same time axis?

Figure A — Scatter correlations (3 panels)
  Each point = one well at one timepoint.
  Colour encodes row_group; shape encodes timepoint bracket.
  Panels:
    (a) NFAT inside  vs  tumour death (norm)
    (b) NFAT inside  vs  infiltration (inside_fraction)
    (c) NFAT spatial selectivity  vs  migration (density_ratio)

Figure B — Overlay time-course (4 metrics normalised 0–1)
  One panel per cell-line comparison (BLM, MM231).
  All 4 metrics shown on [0,1] scale after min-max normalisation per metric.
  Allows visual inspection of temporal ordering.

Outputs
-------
nfat_scatter_BLM.png / nfat_scatter_MM231.png
nfat_overlay_BLM.png / nfat_overlay_MM231.png
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

NFAT_COLS = {"c06", "c07", "c08", "c09"}

COMPARE_GROUPS = {
    "BLM":   [("BLM_wt",    "#888888", "BLM-wt"),
              ("BLM_gp100", "#E63946", "BLM-gp100")],
    "MM231": [("MM231_wt",    "#457B9D", "MM231-wt"),
              ("MM231_ROPN1", "#2A9D8F", "MM231-ROPN1")],
}

# Time brackets for marker shape
TP_MARKERS = [(0, 6, "o"), (6, 18, "s"), (18, 36, "^"),
              (36, 60, "D"), (60, 84, "P"), (84, 110, "*")]


def is_nfat_well(pos: str) -> bool:
    col = re.search(r"c(\d+)", pos)
    return bool(col and f"c{int(col.group(1)):02d}" in NFAT_COLS)


def tp_marker(h: float) -> str:
    for lo, hi, mk in TP_MARKERS:
        if lo <= h < hi:
            return mk
    return "o"


# ── loaders ────────────────────────────────────────────────────────────────────

def load_nfat() -> pd.DataFrame:
    p = ADIR / "nfat_activation_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["position"].apply(is_nfat_well)].copy()
    denom = df["nfat_act_sum_distal"].replace(0, float("nan"))
    df["nfat_spatial_selectivity"] = df["nfat_act_sum_inside"] / denom
    return df


def _hkey(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy(); df["_hkey"] = df["hours"].round(1); return df

MKEY = ["position", "row_group", "_hkey"]


def load_death() -> pd.DataFrame:
    p = ADIR / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["position"].apply(is_nfat_well)].copy()
    base = (df[df["hours"] < 1]
            .groupby("position")["death_sum_per_0h_area"]
            .mean().rename("base0"))
    df = df.join(base, on="position")
    df["death_norm"] = df["death_sum_per_0h_area"] / df["base0"]
    return _hkey(df[["position", "row_group", "hours", "death_norm"]])


def load_residence() -> pd.DataFrame:
    p = ADIR / "tcell_residence_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["position"].apply(is_nfat_well)].copy()
    return _hkey(df[["position", "row_group", "hours", "inside_fraction"]])


def load_migration() -> pd.DataFrame:
    for name in ("tcell_migration_metrics_v3.csv", "tcell_migration_metrics.csv"):
        p = ADIR / name
        if p.exists():
            df = pd.read_csv(p)
            df = df[df["position"].apply(is_nfat_well)].copy()
            numeric = [c for c in df.select_dtypes("number").columns
                       if c not in ("hours",)]
            if numeric:
                col = "density_ratio" if "density_ratio" in numeric else numeric[0]
                return _hkey(df[["position", "row_group", "hours", col]].rename(
                    columns={col: "migration_metric"}))
    return pd.DataFrame()


def merge_all() -> pd.DataFrame:
    df_n = load_nfat()
    if df_n.empty:
        raise FileNotFoundError("nfat_activation_metrics.csv not found")

    base = _hkey(df_n)[MKEY + ["hours", "nfat_act_sum_inside", "nfat_spatial_selectivity"]].copy()
    for df_extra in [load_death(), load_residence(), load_migration()]:
        if df_extra.empty:
            continue
        drop_cols = [c for c in ["hours"] if c in df_extra.columns]
        base = base.merge(df_extra.drop(columns=drop_cols), on=MKEY, how="left")
    return base


# ── Figure A: scatter panels ───────────────────────────────────────────────────

SCATTER_SPECS = [
    ("nfat_act_sum_inside",      "death_norm",          "NFAT activation\n(inside tumour, Σpx·ADU)", "Tumour death\n(norm. to 0 h)"),
    ("nfat_act_sum_inside",      "inside_fraction",     "NFAT activation\n(inside tumour, Σpx·ADU)", "T-cell infiltration\n(inside fraction)"),
    ("nfat_spatial_selectivity", "migration_metric",    "NFAT spatial selectivity\n(inside / distal)", "T-cell migration\n(density ratio)"),
]


def plot_scatter(family: str, groups: list, df: pd.DataFrame):
    df_f = df[df["row_group"].isin([g[0] for g in groups])].copy()
    color_map = {g[0]: g[1] for g in groups}
    label_map = {g[0]: g[2] for g in groups}

    valid_specs = [(xc, yc, xl, yl) for xc, yc, xl, yl in SCATTER_SPECS
                   if xc in df_f.columns and yc in df_f.columns]
    if not valid_specs:
        print(f"[scatter] No valid column pairs for {family}, skipping.")
        return

    fig, axes = plt.subplots(1, len(valid_specs),
                             figsize=(4.5 * len(valid_specs), 4.5),
                             gridspec_kw={"wspace": 0.45})
    if len(valid_specs) == 1:
        axes = [axes]

    fig.suptitle(
        f"Cross-metric correlations — {family}  ·  TCR-NFAT wells only",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ax, (xc, yc, xl, yl) in zip(axes, valid_specs):
        sub = df_f[[xc, yc, "row_group", "hours"]].dropna()
        for grp, color, lbl in groups:
            g = sub[sub["row_group"] == grp]
            if g.empty:
                continue
            markers = [tp_marker(h) for h in g["hours"]]
            for mk in set(markers):
                idx = [i for i, m in enumerate(markers) if m == mk]
                ax.scatter(
                    g[xc].iloc[idx], g[yc].iloc[idx],
                    color=color, marker=mk, s=40,
                    edgecolors="white", linewidths=0.5,
                    alpha=0.85, zorder=3,
                    label=lbl if mk == markers[0] else "_nolegend_",
                )
            # Pearson r for this group (skip if constant input at early timepoints)
            if len(g) >= 3:
                pair = g[[xc, yc]].dropna()
                if pair[xc].std() > 0 and pair[yc].std() > 0:
                    r, p = pearsonr(pair[xc], pair[yc])
                    ax.annotate(
                        f"r={r:.2f}" + (" *" if p < 0.05 else ""),
                        xy=(0.05, 0.92 - list(color_map.keys()).index(grp) * 0.10),
                        xycoords="axes fraction", fontsize=7, color=color,
                    )

        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].legend(fontsize=8, frameon=False, title="Group", title_fontsize=8)

    # Marker legend (timepoints) in last axis
    for lo, hi, mk in TP_MARKERS:
        axes[-1].scatter([], [], marker=mk, color="#aaa", s=30,
                         label=f"{lo}–{hi} h")
    axes[-1].legend(fontsize=7, frameon=False, title="Timepoint",
                    title_fontsize=7, loc="lower right")

    fname = f"nfat_scatter_{family}"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=150, bbox_inches="tight")
        print(f"Saved {fname}.{ext}")
    plt.close(fig)


# ── Figure B: 4-metric normalised overlay ─────────────────────────────────────

OVERLAY_METRICS = [
    ("nfat_act_sum_inside",   "NFAT activation\n(inside)"),
    ("inside_fraction",       "Infiltration"),
    ("migration_metric",      "Migration"),
    ("death_norm",            "Tumour death"),
]
OVERLAY_COLORS = ["#E63946", "#457B9D", "#2A9D8F", "#F4A261"]


def minmax(s: pd.Series) -> pd.Series:
    lo, hi = s.min(), s.max()
    if hi == lo:
        return s * 0.0
    return (s - lo) / (hi - lo)


def plot_overlay(family: str, groups: list, df: pd.DataFrame):
    df_f = df[df["row_group"].isin([g[0] for g in groups])].copy()
    color_map = {g[0]: g[1] for g in groups}

    fig, axes = plt.subplots(1, len(groups),
                             figsize=(5.5 * len(groups), 4.5),
                             gridspec_kw={"wspace": 0.35},
                             sharey=True)
    if len(groups) == 1:
        axes = [axes]

    fig.suptitle(
        f"4-signal overlay (min–max normalised) — {family}  ·  TCR-NFAT wells",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ax, (grp_key, grp_color, grp_lbl) in zip(axes, groups):
        g = df_f[df_f["row_group"] == grp_key].sort_values("hours")
        ax.set_title(grp_lbl, fontsize=10, fontweight="bold", color=grp_color)

        for (col, lbl), mcolor in zip(OVERLAY_METRICS, OVERLAY_COLORS):
            if col not in g.columns:
                continue
            agg = g.groupby("hours")[col].mean().reset_index()
            agg[col] = minmax(agg[col])
            ax.plot(agg["hours"], agg[col],
                    color=mcolor, lw=2, marker="o", ms=4, label=lbl, zorder=3)

        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_xlim(-2, 100)
        ax.set_xticks([0, 12, 24, 48, 72, 96])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if ax is axes[0]:
            ax.set_ylabel("Normalised value (0–1)", fontsize=9)
            ax.legend(fontsize=8, frameon=False, loc="upper left")

    fname = f"nfat_overlay_{family}"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=150, bbox_inches="tight")
        print(f"Saved {fname}.{ext}")
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    merged = merge_all()

    for family, groups in COMPARE_GROUPS.items():
        plot_scatter(family, groups, merged)
        plot_overlay(family, groups, merged)

    print("\nDone.")


if __name__ == "__main__":
    main()
