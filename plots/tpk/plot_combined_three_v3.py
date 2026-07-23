#!/usr/bin/env python3
"""
Combined 3×2 figure for TPK077 + TPK039 + TPK072.
Rows: Migration (density_ratio) | Infiltration (inside_fraction) | Death (death_intensity_mean)
Cols: Per-experiment timecourse | Combined mean±SEM
Only tumor_plus_tils_10_1 vs only_tumor (death only) vs tumor_plus_cisplatin (death only).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Configuration ────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent.parent.parent

EXPERIMENTS = [
    {
        "label": "Patient #1",
        "path": BASE / "260123 TPK039 co-culture SH/analysis_output",
        "exclude": ["r06c07"],
        "color": "#457B9D",
        "marker": "s",
    },
    {
        "label": "Patient #2",
        "path": BASE / "260130 TPK072 co-culture SH/analysis_output",
        "exclude": [],
        "color": "#2A9D8F",
        "marker": "^",
    },
    {
        "label": "Patient #3",
        "path": BASE / "260116 TPK077 co-culture SH/analysis_output",
        "exclude": ["r02c03","r02c04","r03c04","r04c02","r05c02","r05c03","r06c02"],
        "color": "#E63946",
        "marker": "o",
    },
]

BIN_HOURS = [0,4,8,12,16,20,24,28,32,36,40,44,48,72,96,120]

OUTPUT_DIR = BASE / "Figure"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────────────

def bin_hours(h: float) -> float:
    return min(BIN_HOURS, key=lambda b: abs(b - h))


def load(exp: dict, csv_name: str, group: str, metric: str) -> pd.DataFrame:
    p = exp["path"] / csv_name
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    excl = exp.get("exclude", [])
    if excl:
        df = df[~df["position"].isin(excl)]
    df = df[df["row_group"] == group].copy()
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(bin_hours)

    # Normalise death to 4h baseline per well
    if metric == "death_intensity_mean":
        t4 = df[df["hours_bin"] == 4].groupby("position")[metric].mean()
        df["_norm"] = df.apply(
            lambda r: r[metric] / t4.get(r["position"], np.nan), axis=1)
        df = df.dropna(subset=["_norm"])
        metric = "_norm"

    mean = df.groupby("hours_bin")[metric].mean()
    sem  = df.groupby("hours_bin")[metric].sem().fillna(0)
    return pd.DataFrame({"mean": mean, "sem": sem})


def plot_timecourse(ax, exp, data, color, marker, label=None, alpha=1.0, lw=1.5):
    if data.empty:
        return
    x = data.index.values.astype(float)
    y = data["mean"].values
    e = data["sem"].values
    ax.plot(x, y, color=color, marker=marker, lw=lw, ms=5, label=label, alpha=alpha)
    ax.fill_between(x, y-e, y+e, color=color, alpha=0.15)


# ── Panel builders ───────────────────────────────────────────────────────────

METRICS = {
    "migration":    ("tcell_migration_metrics_v3.csv", "density_ratio",        "T-cell Migration\nDensity Ratio"),
    "infiltration": ("tcell_residence_metrics.csv",    "inside_fraction",      "T-cell Infiltration\nInside Fraction"),
    "death":        ("tumor_death_metrics.csv",        "death_intensity_mean", "Tumor Death\nSYTOX Intensity"),
}

GROUPS_MIGRATION    = ["tumor_plus_tils_10_1"]
GROUPS_INFILTRATION = ["tumor_plus_tils_10_1"]
GROUPS_DEATH        = ["only_tumor", "tumor_plus_tils_10_1"]

GROUP_STYLES = {
    "tumor_plus_tils_10_1":  dict(ls="-",  label="+ TILs"),
    "only_tumor":            dict(ls="--", label="Tumor only"),
}

MAX_HOURS = float("inf")  # set to 96.0 in mini mode

DEATH_4H_NORM: dict = {}  # filled at runtime: {exp_label: {position: val_4h}}

# ── Main figure ───────────────────────────────────────────────────────────────

def make_combined_figure():
    fig, axes = plt.subplots(3, 2, figsize=(12, 10),
                             gridspec_kw={"hspace": 0.45, "wspace": 0.35})

    row_keys = ["migration", "infiltration", "death"]
    row_groups = {
        "migration":    GROUPS_MIGRATION,
        "infiltration": GROUPS_INFILTRATION,
        "death":        GROUPS_DEATH,
    }

    # ── Left column: per-experiment lines ────────────────────────────────────
    for row_i, rk in enumerate(row_keys):
        ax = axes[row_i, 0]
        csv, metric, ylabel = METRICS[rk]
        groups = row_groups[rk]

        for exp in EXPERIMENTS:
            for gk in groups:
                d = load(exp, csv, gk, metric)
                gs = GROUP_STYLES[gk]
                # For multi-group rows: vary line style per group, color per exp
                # For single-group rows: one line per experiment
                lbl = f"{exp['label']}" if len(groups) == 1 else f"{exp['label']} — {gs['label']}"
                plot_timecourse(
                    ax, exp, d,
                    color=exp["color"],
                    marker=exp["marker"] if gk == "tumor_plus_tils_10_1" else "",
                    label=lbl,
                    lw=1.8 if gk == "tumor_plus_tils_10_1" else 1.0,
                    alpha=1.0 if gk == "tumor_plus_tils_10_1" else 0.6,
                )
                if len(groups) > 1 and gk != "tumor_plus_tils_10_1":
                    # Override linestyle for non-TIL groups
                    ax.lines[-1].set_linestyle(gs["ls"])

        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(3 if rk == "death" else -2, 100)
        ax.tick_params(labelsize=8)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ncol = 2 if len(handles) > 6 else 1
            ax.legend(handles, labels, fontsize=6.0, frameon=False,
                      loc="upper left", ncol=ncol)
        ax.set_title("Per experiment", fontsize=9, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)

    # ── Right column: combined mean ± SEM ────────────────────────────────────
    for row_i, rk in enumerate(row_keys):
        ax = axes[row_i, 1]
        csv, metric, ylabel = METRICS[rk]
        groups = row_groups[rk]

        # Collect all data pooled across experiments
        for gk in groups:
            frames = []
            for exp in EXPERIMENTS:
                p = exp["path"] / csv
                if not p.exists():
                    continue
                df = pd.read_csv(p)
                excl = exp.get("exclude", [])
                if excl:
                    df = df[~df["position"].isin(excl)]
                df = df[df["row_group"] == gk].copy()
                df = df[df["hours"] <= MAX_HOURS]
                df["hours_bin"] = df["hours"].apply(bin_hours)
                frames.append(df)

            if not frames:
                continue

            all_df = pd.concat(frames, ignore_index=True)
            # Mean per well per bin, then mean±SEM across wells
            per_well = all_df.groupby(["hours_bin","position"])[metric].mean().reset_index()
            combo_mean = per_well.groupby("hours_bin")[metric].mean()
            combo_sem  = per_well.groupby("hours_bin")[metric].sem().fillna(0)

            gs = GROUP_STYLES[gk]
            color = "#333333" if gk == "tumor_plus_tils_10_1" else "#888888"
            lw    = 2.0        if gk == "tumor_plus_tils_10_1" else 1.2
            x = combo_mean.index.values.astype(float)
            y = combo_mean.values
            e = combo_sem.values
            ax.plot(x, y, color=color, lw=lw, ls=gs["ls"], marker="o" if gk=="tumor_plus_tils_10_1" else "",
                    ms=5, label=gs["label"])
            ax.fill_between(x, y-e, y+e, color=color, alpha=0.15)

        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xlim(3 if rk == "death" else -2, 100)
        ax.tick_params(labelsize=8)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=7, frameon=False,
                      loc="upper left")
        ax.set_title("Combined (all patients)", fontsize=9, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)

    fig.suptitle("T-cell Co-culture Analysis — Migration, Infiltration & Tumor Death",
                 fontsize=11, fontweight="bold", y=0.98)

    for fmt in ("png", "pdf"):
        out = OUTPUT_DIR / f"combined_full_v3_3exp.{fmt}"
        fig.savefig(out, dpi=180 if fmt == "png" else 150,
                    bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")

    plt.close(fig)


def make_death_figure():
    """Standalone: per-experiment death timecourse (bottom-left panel of combined figure)."""
    csv, metric, ylabel = METRICS["death"]
    groups = GROUPS_DEATH

    fig, ax = plt.subplots(figsize=(6, 4.5))

    for exp in EXPERIMENTS:
        for gk in groups:
            d = load(exp, csv, gk, metric)
            if d.empty:
                continue
            gs = GROUP_STYLES[gk]
            lbl = f"{exp['label']} — {gs['label']}"
            plot_timecourse(
                ax, exp, d,
                color=exp["color"],
                marker=exp["marker"] if gk == "tumor_plus_tils_10_1" else "",
                label=lbl,
                lw=1.8 if gk == "tumor_plus_tils_10_1" else 1.0,
                alpha=1.0 if gk == "tumor_plus_tils_10_1" else 0.6,
            )
            if gk != "tumor_plus_tils_10_1":
                ax.lines[-1].set_linestyle(gs["ls"])

    ax.set_xlabel("Time (h)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_xlim(3, 100)
    ax.tick_params(labelsize=9)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=7, frameon=False, loc="upper left", ncol=2)
    ax.set_title("Tumor Death — Per Patient", fontsize=10, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    for fmt in ("png", "pdf"):
        out = OUTPUT_DIR / f"tumor_death_per_exp.{fmt}"
        fig.savefig(out, dpi=180 if fmt == "png" else 150,
                    bbox_inches="tight", facecolor="white")
        print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true",
                    help="Use analysis_output_mini for TPK039 & TPK077 (match TPK072 range)")
    ap.add_argument("--output-dir", default=None,
                    help="Override output directory (default: Figure/)")
    args = ap.parse_args()

    if args.mini:
        for exp in EXPERIMENTS:
            if exp["label"] in ("Patient #1", "Patient #3"):
                exp["path"] = Path(str(exp["path"]).replace(
                    "analysis_output", "analysis_output_mini"))
        BIN_HOURS[:] = [h for h in BIN_HOURS if h <= 96]
        MAX_HOURS = 96.0

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    make_combined_figure()
    make_death_figure()
