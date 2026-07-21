#!/usr/bin/env python3
"""
TIL tumour infiltration kinetics — TPK patient co-cultures.

Metric: inside_fraction = T-cells inside tumour mask / total T-cells
Source: tcell_residence_metrics.csv (per well, per timepoint)

Groups shown: TIL 10:1 / 20:1 / 30:1  (cisplatin excluded — no T-cells)

Layout
------
Figure 1  (infiltration_tpk_per_exp.pdf)
  1 row × 3 cols (TPK077 | TPK039 | TPK072)
  Three TIL ratios per panel; per-well thin lines for 10:1
  Colour = ratio; linestyle distinguishes ratios

Figure 2  (infiltration_tpk_overlay.pdf)
  Single panel — all 3 patients overlaid, 10:1 only
  Colour = patient (consistent with death figures)
  Per-well thin lines per patient
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import sem as scipy_sem

BASE   = Path(__file__).parent.parent
OUTDIR = BASE / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = [
    {"id": "Patient #1",
     "path": BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "color": "#457B9D", "marker": "s",
     "exclude": {"r06c07"}},
    {"id": "Patient #2",
     "path": BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "color": "#2A9D8F", "marker": "^",
     "exclude": set()},
    {"id": "Patient #3",
     "path": BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "color": "#E63946", "marker": "o",
     "exclude": {"r02c03","r02c04","r04c02","r05c02","r05c03","r06c02"}},
]

# 10:1 only
RATIO_STYLE = {
    "tumor_plus_tils_10_1": dict(label="+ TILs", color="#E63946", ls="-",  lw=2.0, alpha=1.0,  zorder=3),
}

VALID_HOURS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 72, 96, 120]
METRIC    = "inside_fraction"
MAX_HOURS = float("inf")


# ── helpers ───────────────────────────────────────────────────────────────────

def snap_hour(h: float):
    """0h uses strict ±1h so ~2h timepoints (e.g. BLM 1.97h) are skipped."""
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    dist = abs(nearest - h)
    if nearest == 0:
        tol = 1.0
    elif nearest <= 48:
        tol = 2.0
    else:
        tol = 5.0
    return float(nearest) if dist <= tol else float('nan')


def load_exp(exp: dict) -> pd.DataFrame:
    p = exp["path"] / "tcell_residence_metrics.csv"
    if not p.exists():
        print(f"[WARN] Not found: {p}")
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    # keep TIL groups only
    df = df[df["row_group"].str.startswith("tumor_plus_tils")]
    df = df[df["hours"] <= MAX_HOURS]
    df["experiment"] = exp["id"]
    df["hours_bin"]  = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    # Keep only the single measurement closest to each valid timepoint per position/group
    df["_dist"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_dist")
            .drop_duplicates(subset=["position", "row_group", "hours_bin"])
            .drop(columns=["_dist"]))
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    return summarise_metric(df, METRIC)


def draw_ratio(ax, df, grp, rstyle, marker):
    sub = df[df["row_group"] == grp]
    if sub.empty:
        return
    smry = summarise(sub)
    if smry.empty or smry["mean"].isna().all():
        return

    x = smry["hours_bin"].values
    y = smry["mean"].values
    mask = ~np.isnan(y)
    ax.plot(x[mask], y[mask],
            color=rstyle["color"], ls=rstyle["ls"],
            lw=rstyle["lw"], alpha=rstyle["alpha"],
            marker=marker if grp == "tumor_plus_tils_10_1" else "",
            ms=5, zorder=rstyle["zorder"])


def style_ax(ax, title="", ylabel="T-cell infiltration\nInside fraction"):
    ax.set_xlim(-3, 100)
    ax.set_ylim(0, None)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (h)", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top","right"]].set_visible(False)


def summarise_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    recs = []
    for hb, g in df.groupby("hours_bin"):
        vals = g[metric].dropna()
        recs.append({"hours_bin": hb,
                     "mean": vals.mean() if len(vals) else np.nan,
                     "sem":  float(scipy_sem(vals)) if len(vals) > 1 else 0.0})
    return pd.DataFrame(recs).sort_values("hours_bin")


# ── Figure 1: per-experiment, all ratios ─────────────────────────────────────

def fig_per_experiment(all_data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle(
        "TIL Tumor Infiltration — Per Patient",
        fontsize=10, fontweight="bold", y=1.03,
    )

    for ax, exp in zip(axes, EXPERIMENTS):
        df  = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        mkr = exp["marker"]

        for grp, rstyle in RATIO_STYLE.items():
            draw_ratio(ax, df, grp, rstyle, mkr)

        style_ax(ax, title=exp["id"])

        handles = [Line2D([0],[0], color=s["color"], lw=s["lw"], ls=s["ls"],
                          marker=mkr if g == "tumor_plus_tils_10_1" else "",
                          ms=5, label=s["label"])
                   for g, s in RATIO_STYLE.items()]
        ax.legend(handles=handles, fontsize=6.5, frameon=False, loc="upper left")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"infiltration_tpk_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 2: 3 patients overlaid, 10:1 only ─────────────────────────────────

def fig_overlay(all_data: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    fig.suptitle(
        "TIL Tumor Infiltration — 3 Patients Overlaid",
        fontsize=10, fontweight="bold",
    )

    for exp in EXPERIMENTS:
        df  = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        grp = "tumor_plus_tils_10_1"
        sub = df[df["row_group"] == grp]
        if sub.empty:
            continue

        smry = summarise(sub)
        x = smry["hours_bin"].values
        y = smry["mean"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask],
                color=exp["color"], ls="-", lw=2.0,
                marker=exp["marker"], ms=5,
                label=exp["id"], zorder=3)

    style_ax(ax, title="")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left",
              title="Patient", title_fontsize=7.5)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"infiltration_tpk_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 3: T-cell count inside tumor mask, per experiment ─────────────────

def fig_count_per_experiment(all_data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle(
        "T-cells Inside Tumor Mask — Per Patient",
        fontsize=10, fontweight="bold", y=1.03,
    )
    for ax, exp in zip(axes, EXPERIMENTS):
        df = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        sub = df[df["row_group"] == "tumor_plus_tils_10_1"]
        if sub.empty:
            continue
        smry = summarise_metric(sub, "inside_count")
        x, y, e = smry["hours_bin"].values, smry["mean"].values, smry["sem"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], color=exp["color"], lw=2.0,
                marker=exp["marker"], ms=5)
        ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                        color=exp["color"], alpha=0.15)
        style_ax(ax, title=exp["id"], ylabel="T-cells inside tumor\nCount")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"infiltration_count_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 4: T-cell count inside tumor mask, 3 patients overlaid ────────────

def fig_count_overlay(all_data: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    fig.suptitle(
        "T-cells Inside Tumor Mask — 3 Patients Overlaid",
        fontsize=10, fontweight="bold",
    )
    for exp in EXPERIMENTS:
        df = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        sub = df[df["row_group"] == "tumor_plus_tils_10_1"]
        if sub.empty:
            continue
        smry = summarise_metric(sub, "inside_count")
        x, y, e = smry["hours_bin"].values, smry["mean"].values, smry["sem"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], color=exp["color"], ls="-", lw=2.0,
                marker=exp["marker"], ms=5, label=exp["id"], zorder=3)
        ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                        color=exp["color"], alpha=0.12)
    style_ax(ax, title="", ylabel="T-cells inside tumor\nCount (mean ± SEM)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left",
              title="Patient", title_fontsize=7.5)
    for ext in ("pdf", "png"):
        p = OUTDIR / f"infiltration_count_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    all_data = {}
    for exp in EXPERIMENTS:
        df = load_exp(exp)
        if df.empty:
            print(f"[WARN] No residence data for {exp['id']}")
            continue
        all_data[exp["id"]] = df
        print(f"Loaded {exp['id']}: {df['position'].nunique()} wells, "
              f"groups: {sorted(df['row_group'].unique())}")

    if not all_data:
        return

    fig_per_experiment(all_data)
    fig_overlay(all_data)
    fig_count_per_experiment(all_data)
    fig_count_overlay(all_data)
    print("\nDone.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true",
                    help="Use analysis_output_mini for TPK039 & TPK077")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    if args.mini:
        for exp in EXPERIMENTS:
            if exp["id"] in ("Patient #1", "Patient #3"):
                exp["path"] = Path(str(exp["path"]).replace(
                    "analysis_output", "analysis_output_mini"))
        MAX_HOURS = 96.0
    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)
    main()
