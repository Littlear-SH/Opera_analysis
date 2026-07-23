#!/usr/bin/env python3
"""
Tumour killing — TIL 10:1 vs tumor only, 3 patients.

SYTOX death metric (death_sum_per_0h_area), normalised to each well's 4 h
baseline.  Two curves per patient:
  solid + marker  = +TILs (tumor_plus_tils_10_1)
  dashed          = tumor only (only_tumor)

Legend: colour = patient, line style = condition.

Outputs
-------
Figure/tumor_killing_tils_overlay.pdf/.png   — 3 patients overlaid
Figure/tumor_killing_tils_per_exp.pdf/.png   — 1×3, one panel per patient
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

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # plots/ for plot_config
import plot_config as pc

COHORT = "tpk"
METRIC = "death_sum_per_0h_area"

# Populated from plot_config.json in main() — see configure()
EXPERIMENTS: list = []
OUTDIR: Path = Path(".")
TIL_GROUP = OT_GROUP = ""
REF_HOUR = 4.0
VALID_HOURS: list = []
MAX_HOURS = 97.0


def configure(config_path=None) -> None:
    """Load experiment definitions and timepoint grid from the JSON config."""
    global EXPERIMENTS, OUTDIR, TIL_GROUP, OT_GROUP, REF_HOUR, VALID_HOURS, MAX_HOURS
    pc.set_config_path(config_path)
    EXPERIMENTS = pc.load_cohort(COHORT)
    OUTDIR = pc.get_outdir(COHORT)
    tp = pc.get_timepoints(COHORT)
    VALID_HOURS = tp["valid_hours"]
    MAX_HOURS   = tp["max_hours"]
    REF_HOUR    = tp["ref_hour"]
    # Row-group names come from the first experiment (uniform within a cohort)
    TIL_GROUP = pc.group_of(EXPERIMENTS[0], "til")
    OT_GROUP  = pc.group_of(EXPERIMENTS[0], "tumor_only")


# ── helpers ───────────────────────────────────────────────────────────────────

def xlim() -> tuple[float, float]:
    """X-axis range derived from the configured timepoint grid."""
    return (-3, max(VALID_HOURS) + 2)


def snap_hour(h: float):
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    dist = abs(nearest - h)
    tol = 1.0 if nearest == 0 else (2.0 if nearest <= 48 else 5.0)
    return float(nearest) if dist <= tol else float("nan")


def load_exp(exp: dict) -> pd.DataFrame:
    p = exp["path"] / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    df = df[df["hours_bin"] <= max(VALID_HOURS)]
    df["_dist"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_dist")
            .drop_duplicates(subset=["position", "row_group", "hours_bin"])
            .drop(columns=["_dist"]))
    return df


def summarise_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Normalise each well to its 4 h value, return mean ± SEM per bin."""
    sub = df[df["row_group"] == group].copy()
    if sub.empty:
        return pd.DataFrame()
    t4 = sub[sub["hours_bin"] == REF_HOUR].groupby("position")[METRIC].mean()
    sub["_norm"] = sub.apply(lambda r: r[METRIC] / t4.get(r["position"], np.nan), axis=1)
    sub = sub.dropna(subset=["_norm"])
    recs = []
    for hb, g in sub.groupby("hours_bin"):
        vals = g["_norm"].dropna()
        recs.append({"hours_bin": hb,
                     "mean": vals.mean() if len(vals) else np.nan,
                     "sem":  float(scipy_sem(vals)) if len(vals) > 1 else 0.0})
    return pd.DataFrame(recs).sort_values("hours_bin")


def plot_line(ax, smry, color, marker, lw=2.0, ls="-", alpha=1.0, label=None):
    if smry.empty or smry["mean"].isna().all():
        return
    x = smry["hours_bin"].values.astype(float)
    y = smry["mean"].values
    e = smry["sem"].values
    mask = ~np.isnan(y)
    ax.plot(x[mask], y[mask], color=color, lw=lw, ls=ls,
            marker=marker, ms=5, alpha=alpha, label=label, zorder=3)
    ax.fill_between(x[mask], (y - e)[mask], (y + e)[mask],
                    color=color, alpha=0.10)


def style_ax(ax, title=""):
    ax.axhline(1.0, color="#999", lw=0.9, ls="--", zorder=0)
    ax.set_xlim(*xlim())
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (h)", fontsize=9)
    ax.set_ylabel(f"Norm. SYTOX\n(rel. to {int(REF_HOUR)} h)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def make_legend_handles(experiments):
    """Colour handles (patient) + line-style handles (condition)."""
    patient_handles = [
        Line2D([0], [0], color=e["color"], marker=e["marker"], ms=5, lw=2.0,
               label=e["id"])
        for e in experiments
    ]
    cond_handles = [
        Line2D([0], [0], color="#555", lw=2.0, ls="-",  label="+TILs"),
        Line2D([0], [0], color="#555", lw=1.4, ls="--", label="Tumor only"),
    ]
    return patient_handles, cond_handles


# ── Figure 1: 3 patients overlaid ─────────────────────────────────────────────

def fig_overlay(all_dfs: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fig.suptitle("Tumour Killing — 3 Patients Overlaid",
                 fontsize=10, fontweight="bold")

    for exp in EXPERIMENTS:
        df = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        plot_line(ax, summarise_group(df, TIL_GROUP),
                  exp["color"], exp["marker"], lw=2.0, ls="-",  alpha=1.0)
        plot_line(ax, summarise_group(df, OT_GROUP),
                  exp["color"], "",            lw=1.4, ls="--", alpha=0.75)

    style_ax(ax)

    patient_h, cond_h = make_legend_handles(EXPERIMENTS)
    leg1 = ax.legend(handles=patient_h, fontsize=8, frameon=False,
                     loc="upper left", title="Patient", title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=cond_h, fontsize=8, frameon=False,
              loc="center left", bbox_to_anchor=(0, 0.55))

    for ext in ("pdf", "png"):
        p = OUTDIR / f"tumor_killing_tils_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


# ── Figure 2: per-patient panels ──────────────────────────────────────────────

def fig_per_experiment(all_dfs: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle("Tumour Killing — Per Patient",
                 fontsize=10, fontweight="bold", y=1.03)

    for ax, exp in zip(axes, EXPERIMENTS):
        df = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        plot_line(ax, summarise_group(df, TIL_GROUP),
                  exp["color"], exp["marker"], lw=2.0, ls="-",  alpha=1.0,
                  label="+TILs")
        plot_line(ax, summarise_group(df, OT_GROUP),
                  exp["color"], "",            lw=1.4, ls="--", alpha=0.75,
                  label="Tumor only")
        style_ax(ax, title=exp["id"])
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"tumor_killing_tils_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


# ── Figure 3: co-culture / tumor-only ratio ───────────────────────────────────

def compute_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per timepoint: mean_norm(+TILs) / mean_norm(tumor only).
    Both normalised to their own 4 h baseline first.
    Returns DataFrame with hours_bin, ratio, sem_ratio.
    """
    til_smry = summarise_group(df, TIL_GROUP)
    ot_smry  = summarise_group(df, OT_GROUP)
    if til_smry.empty or ot_smry.empty:
        return pd.DataFrame()
    merged = til_smry.set_index("hours_bin").join(
        ot_smry.set_index("hours_bin"), lsuffix="_til", rsuffix="_ot", how="inner"
    )
    merged = merged[merged["mean_ot"] > 0].copy()
    merged["ratio"] = merged["mean_til"] / merged["mean_ot"]
    # Error propagation: SEM(a/b) ≈ (a/b) * sqrt((sem_a/a)^2 + (sem_b/b)^2)
    merged["sem_ratio"] = merged["ratio"] * np.sqrt(
        (merged["sem_til"] / merged["mean_til"].replace(0, np.nan)) ** 2 +
        (merged["sem_ot"]  / merged["mean_ot"].replace(0, np.nan)) ** 2
    )
    merged["sem_ratio"] = merged["sem_ratio"].fillna(0)
    return merged.reset_index()[["hours_bin", "ratio", "sem_ratio"]].sort_values("hours_bin")


def plot_ratio_line(ax, ratio_df, color, marker, label):
    if ratio_df.empty:
        return
    x = ratio_df["hours_bin"].values.astype(float)
    y = ratio_df["ratio"].values
    e = ratio_df["sem_ratio"].values
    mask = ~np.isnan(y)
    ax.plot(x[mask], y[mask], color=color, lw=2.0,
            marker=marker, ms=5, label=label, zorder=3)
    ax.fill_between(x[mask], (y - e)[mask], (y + e)[mask],
                    color=color, alpha=0.12)


def fig_ratio(all_dfs: dict) -> None:
    # ── overlaid ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fig.suptitle("Tumour Killing — +TILs / Tumor Only",
                 fontsize=10, fontweight="bold")

    for exp in EXPERIMENTS:
        df = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        ratio_df = compute_ratio(df)
        plot_ratio_line(ax, ratio_df, exp["color"], exp["marker"], exp["id"])

    ax.axhline(1.0, color="#999", lw=0.9, ls="--", zorder=0, label="No difference")
    ax.set_xlim(*xlim())
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Time (h)", fontsize=9)
    ax.set_ylabel("Norm. SYTOX ratio\n(+TILs / Tumor only)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left",
              title="Patient", title_fontsize=8)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"tumor_killing_ratio_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)

    # ── per-patient panels ────────────────────────────────────────────────────
    fig2, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                              gridspec_kw={"wspace": 0.38})
    fig2.suptitle("Tumour Killing Ratio — Per Patient (+TILs / Tumor Only)",
                  fontsize=10, fontweight="bold", y=1.03)

    for ax2, exp in zip(axes, EXPERIMENTS):
        df = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        ratio_df = compute_ratio(df)
        plot_ratio_line(ax2, ratio_df, exp["color"], exp["marker"], exp["id"])
        ax2.axhline(1.0, color="#999", lw=0.9, ls="--", zorder=0)
        ax2.set_xlim(*xlim())
        ax2.set_ylim(bottom=0)
        ax2.set_title(exp["id"], fontsize=9, fontweight="bold")
        ax2.set_xlabel("Time (h)", fontsize=9)
        ax2.set_ylabel("Norm. SYTOX ratio\n(+TILs / Tumor only)", fontsize=9)
        ax2.tick_params(labelsize=8)
        ax2.spines[["top", "right"]].set_visible(False)
        ax2.legend(fontsize=7.5, frameon=False)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"tumor_killing_ratio_per_exp.{ext}"
        fig2.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig2)


def main():
    all_dfs = {}
    for exp in EXPERIMENTS:
        df = load_exp(exp)
        if df.empty:
            print(f"[WARN] No data for {exp['id']}")
            continue
        all_dfs[exp["id"]] = df
        print(f"Loaded {exp['id']}: {df['position'].nunique()} wells")
    if not all_dfs:
        return
    fig_overlay(all_dfs)
    fig_per_experiment(all_dfs)
    fig_ratio(all_dfs)
    print("\nDone.")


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
    main()
