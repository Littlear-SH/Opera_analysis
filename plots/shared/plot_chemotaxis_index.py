#!/usr/bin/env python3
"""
Chemotaxis Index comparison — 3 TPK patients.
CI = (D_toward - D_away) / (D_toward + D_away)  ∈ [-1, +1]
Source: migration_enhanced_10_1.csv per experiment.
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
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # plots/ for plot_config
import plot_config as pc

COHORT = "tpk"

# Populated from plot_config.json — see configure()
EXPERIMENTS: list = []
OUTDIR: Path = Path(".")
VALID_HOURS: list = []
MAX_HOURS = float("inf")


def configure(config_path=None) -> None:
    """Load experiment definitions and timepoint grid from the JSON config."""
    global EXPERIMENTS, OUTDIR, VALID_HOURS, MAX_HOURS
    pc.set_config_path(config_path)
    EXPERIMENTS = pc.load_cohort(COHORT)
    OUTDIR = pc.get_outdir(COHORT)
    tp = pc.get_timepoints(COHORT)
    VALID_HOURS = tp["valid_hours"]
    MAX_HOURS   = tp["max_hours"]


def xlim() -> tuple[float, float]:
    """X-axis range derived from the configured timepoint grid."""
    return (-3, max(VALID_HOURS) + 2)


def snap_hour(h):
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    dist = abs(nearest - h)
    tol = 1.0 if nearest == 0 else (2.0 if nearest <= 48 else 5.0)
    return float(nearest) if dist <= tol else float("nan")


def load_exp(exp):
    p = exp["path"] / "migration_enhanced_10_1.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin", "chemotaxis_index"])
    return df[df["hours_bin"] <= max(VALID_HOURS)]


def summarise(df):
    recs = []
    for hb, g in df.groupby("hours_bin"):
        vals = g["chemotaxis_index"].dropna()
        recs.append({"hours_bin": hb,
                     "mean": vals.mean() if len(vals) else np.nan,
                     "sem":  float(scipy_sem(vals)) if len(vals) > 1 else 0.0})
    return pd.DataFrame(recs).sort_values("hours_bin")


def make_figures(all_data):
    # ── Figure 1: per-patient panels ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle("Migration Index — Per Patient",
                 fontsize=10, fontweight="bold", y=1.03)

    for ax, exp in zip(axes, EXPERIMENTS):
        df = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        smry = summarise(df)
        x, y, e = smry["hours_bin"].values, smry["mean"].values, smry["sem"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], color=exp["color"], lw=2.0,
                marker=exp["marker"], ms=5)
        ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                        color=exp["color"], alpha=0.15)
        ax.axhline(0, color="#999", lw=0.8, ls="--", zorder=0)
        ax.set_xlim(*xlim()); ax.set_ylim(-0.5, 0.5)
        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel("Migration Index", fontsize=8)
        ax.set_title(exp["id"], fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)
        ax.spines[["top","right"]].set_visible(False)

    for ext in ("pdf","png"):
        p = OUTDIR / f"chemotaxis_index_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)

    # ── Figure 2: 3 patients overlaid ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fig.suptitle("Migration Index — 3 Patients Overlaid",
                 fontsize=10, fontweight="bold")

    for exp in EXPERIMENTS:
        df = all_data.get(exp["id"])
        if df is None or df.empty:
            continue
        smry = summarise(df)
        x, y, e = smry["hours_bin"].values, smry["mean"].values, smry["sem"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask], color=exp["color"], lw=2.0,
                marker=exp["marker"], ms=5, label=exp["id"], zorder=3)
        ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                        color=exp["color"], alpha=0.12)

    ax.axhline(0, color="#999", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(*xlim()); ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("Time (h)", fontsize=10)
    ax.set_ylabel("Migration Index", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left",
              title="Patient", title_fontsize=8)
    ax.tick_params(labelsize=9)
    ax.spines[["top","right"]].set_visible(False)

    for ext in ("pdf","png"):
        p = OUTDIR / f"chemotaxis_index_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    pc.add_config_arg(ap)
    ap.add_argument("--mini", action="store_true",
                    help="Use analysis_output_mini instead of analysis_output")
    ap.add_argument("--output-dir", default=None,
                    help="Override the figure output directory")
    args = ap.parse_args()

    configure(args.plot_config)

    if args.mini:
        for exp in EXPERIMENTS:
            mini = Path(str(exp["path"]).replace("analysis_output", "analysis_output_mini"))
            if mini.is_dir():
                exp["path"] = mini

    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)

    all_data = {}
    for exp in EXPERIMENTS:
        df = load_exp(exp)
        if df.empty:
            print(f"[WARN] No CI data for {exp['id']}")
            continue
        all_data[exp["id"]] = df
        print(f"Loaded {exp['id']}: {df['position'].nunique()} wells")

    make_figures(all_data)
    print("Done.")
