#!/usr/bin/env python3
"""
plot_nfat_timecourse.py
=======================
Full time-course (0–96 h) of NFAT activation and the three companion metrics,
comparing BLM-wt vs BLM-gp100 and MM231-wt vs MM231-ROPN1.

Figure layout: 2 rows × 4 columns
  Row 0: BLM (wt vs gp100)
  Row 1: MM231 (wt vs ROPN1)
  Columns: NFAT inside | NFAT spatial selectivity | Infiltration | Tumor death

Outputs: nfat_timecourse_BLM.png, nfat_timecourse_MM231.png, nfat_timecourse_all.png
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── constants ──────────────────────────────────────────────────────────────────
NFAT_COLS = {"c06", "c07", "c08", "c09"}   # TCR-NFAT T-cell wells only

# Groups to compare, keyed by cell-line family
COMPARE_GROUPS = {
    "BLM":   [("BLM_wt",    "#888888", "BLM-wt"),
              ("BLM_gp100", "#E63946", "BLM-gp100")],
    "MM231": [("MM231_wt",    "#457B9D", "MM231-wt"),
              ("MM231_ROPN1", "#2A9D8F", "MM231-ROPN1")],
}

# ── helpers ────────────────────────────────────────────────────────────────────

def is_nfat_well(pos: str) -> bool:
    col = re.search(r"c(\d+)", pos)
    return bool(col and f"c{int(col.group(1)):02d}" in NFAT_COLS)


def mean_sem(series: pd.Series):
    v = series.dropna().values
    if len(v) == 0:
        return float("nan"), float("nan")
    return v.mean(), float(scipy_sem(v)) if len(v) > 1 else 0.0


def aggregate_by_time(df: pd.DataFrame, col: str, group_key: str) -> pd.DataFrame:
    """Mean ± SEM per (row_group, hours) for a given column."""
    sub = df[df["position"].apply(is_nfat_well)].copy()
    sub = sub[["row_group", "hours", col]].dropna(subset=[col])
    agg = (sub.groupby(["row_group", "hours"])[col]
              .agg(["mean", "sem", "count"])
              .reset_index())
    agg.columns = ["row_group", "hours", "mean", "sem", "n"]
    agg["sem"] = agg["sem"].fillna(0)
    return agg


# ── loaders ────────────────────────────────────────────────────────────────────

def load_nfat() -> pd.DataFrame:
    p = ADIR / "nfat_activation_metrics.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    df = pd.read_csv(p)
    # Spatial selectivity: ratio of inside to distal activation
    # Guard against division by zero
    denom = df["nfat_act_sum_distal"].replace(0, float("nan"))
    df["nfat_spatial_selectivity"] = df["nfat_act_sum_inside"] / denom
    return df


def load_death() -> pd.DataFrame:
    p = ADIR / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    base = (df[df["hours"] < 1]
            .groupby("position")["death_sum_per_0h_area"]
            .mean().rename("base0"))
    df = df.join(base, on="position")
    df["death_norm"] = df["death_sum_per_0h_area"] / df["base0"]
    return df


def load_residence() -> pd.DataFrame:
    p = ADIR / "tcell_residence_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


# ── plotting ───────────────────────────────────────────────────────────────────

METRICS = [
    # (csv_col, y_label, ref_line, source_loader_key)
    ("nfat_act_sum_inside",      "NFAT act. sum\n(inside tumour)",   None, "nfat"),
    ("nfat_spatial_selectivity", "NFAT spatial selectivity\n(inside / distal)", None, "nfat"),
    ("inside_fraction",          "T-cell infiltration\n(inside fraction)", None, "residence"),
    ("death_norm",               "Tumour death\n(norm. to 0 h)",     1.0,  "death"),
]


def plot_family(family: str, groups: list, dfs: dict, outname: str):
    n_metrics = len(METRICS)
    fig, axes = plt.subplots(
        1, n_metrics,
        figsize=(4.2 * n_metrics, 4.5),
        gridspec_kw={"wspace": 0.42},
    )
    fig.suptitle(
        f"NFAT Experiment — {family}  ·  TCR-NFAT T cells  ·  time-course 0–96 h",
        fontsize=11, fontweight="bold", y=1.03,
    )

    for ci, (col, ylabel, ref, src) in enumerate(METRICS):
        ax = axes[ci]
        df_src = dfs.get(src, pd.DataFrame())
        if df_src.empty or col not in df_src.columns:
            ax.set_visible(False)
            continue

        agg = aggregate_by_time(df_src, col, family)

        for row_key, color, label in groups:
            sub = agg[agg["row_group"] == row_key].sort_values("hours")
            if sub.empty:
                continue
            ax.plot(sub["hours"], sub["mean"],
                    color=color, lw=2, marker="o", ms=5, label=label, zorder=3)
            ax.fill_between(
                sub["hours"],
                sub["mean"] - sub["sem"],
                sub["mean"] + sub["sem"],
                color=color, alpha=0.18, zorder=2,
            )

        if ref is not None:
            ax.axhline(ref, color="#aaa", lw=0.8, ls="--", zorder=1)

        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(-2, 100)
        ax.set_xticks([0, 12, 24, 48, 72, 96])
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if ci == 0:
            ax.legend(fontsize=8, frameon=False)

    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{outname}.{ext}", dpi=150, bbox_inches="tight")
        print(f"Saved {outname}.{ext}")
    plt.close(fig)


def main():
    df_nfat = load_nfat()
    df_death = load_death()
    df_res   = load_residence()

    dfs = {"nfat": df_nfat, "death": df_death, "residence": df_res}

    for family, groups in COMPARE_GROUPS.items():
        # Filter each df to this family's row_groups
        family_keys = [g[0] for g in groups]
        filtered = {
            k: v[v["row_group"].isin(family_keys)].copy() if not v.empty else v
            for k, v in dfs.items()
        }
        plot_family(family, groups, filtered, f"nfat_timecourse_{family}")

    print("\nDone.")


if __name__ == "__main__":
    main()
