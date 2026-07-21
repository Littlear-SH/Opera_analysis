#!/usr/bin/env python3
"""
Excess killing ratio — TPK patient co-cultures.

Metric:  ratio_t = mean(death_sum_per_0h_area[TIL]) / mean(death_sum_per_0h_area[only_tumor])

Calculated per timepoint bin using RAW (un-normalised) death_sum_per_0h_area values.
Dividing by the only_tumor trajectory at each timepoint removes:
  - Tumour growth contribution (both numerator and denominator share the same
    proliferation background when they start from the same cell batch)
  - Any systematic imaging drift

Ratio = 1.0  → TIL-well death identical to tumour-only
Ratio > 1.0  → T-cell-induced excess killing above natural baseline
Ratio < 1.0  → T-cells somehow protective (unlikely; early-timepoint artefact)

Outputs
-------
Figure/excess_killing_tpk_per_exp.pdf/.png   — 1×3, one panel per patient
Figure/excess_killing_tpk_overlay.pdf/.png   — single panel, 3 patients overlaid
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

GROUPS = {
    "tumor_plus_tils_10_1": dict(label="+ TILs",    ls="-",  lw=2.0, alpha=1.0,  zorder=3),
    "tumor_plus_cisplatin": dict(label="Cisplatin",  ls=":",  lw=1.4, alpha=0.75, zorder=1),
}

METRIC    = "death_sum_per_0h_area"
VALID_HOURS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 72, 96, 120]
MAX_HOURS = float("inf")


# ── helpers ───────────────────────────────────────────────────────────────────

def snap_hour(h: float):
    """Return nearest valid hour if within tolerance, else NaN (row will be dropped).
    0h uses strict ±1h tolerance so that ~2h timepoints (e.g. BLM 1.97h) are skipped."""
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    dist = abs(nearest - h)
    if nearest == 0:
        tol = 1.0   # strict: only actual 0h measurements
    elif nearest <= 48:
        tol = 2.0   # ±2h for 4–48h bins
    else:
        tol = 5.0   # looser for sparse late timepoints (72/96/120h)
    return float(nearest) if dist <= tol else float('nan')



def load_exp(exp: dict) -> pd.DataFrame:
    p = exp["path"] / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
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


def norm_to_4h(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise each well's METRIC to its 4h value so all wells start at 1 at t=4h."""
    df = df.copy()
    t4 = df[df["hours_bin"] == 4].groupby("position")[METRIC].mean()
    df["_norm"] = df.apply(lambda r: r[METRIC] / t4.get(r["position"], np.nan), axis=1)
    df = df.dropna(subset=["_norm"])
    return df


def compute_ratio(df: pd.DataFrame, grp: str) -> pd.DataFrame:
    """
    Per timepoint-bin: ratio = mean(grp) / mean(only_tumor), both normalised to 4h.
    SEM propagated using delta method.
    """
    df_norm = norm_to_4h(df)
    ot    = df_norm[df_norm["row_group"] == "only_tumor"].groupby("hours_bin")["_norm"]
    grp_s = df_norm[df_norm["row_group"] == grp].groupby("hours_bin")["_norm"]

    ot_mean  = ot.mean();    ot_sem  = ot.sem().fillna(0)
    grp_mean = grp_s.mean(); grp_sem = grp_s.sem().fillna(0)

    idx = grp_mean.index.intersection(ot_mean.index)
    ratio = (grp_mean[idx] / ot_mean[idx]).replace([np.inf, -np.inf], np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_se = np.sqrt((grp_sem[idx]/grp_mean[idx])**2 +
                         (ot_sem[idx]/ot_mean[idx])**2).fillna(0)
    sem_ratio = (ratio * rel_se).fillna(0)

    return pd.DataFrame({"hours_bin": idx,
                         "ratio": ratio.values,
                         "sem":   sem_ratio.values}).dropna(subset=["ratio"])


def style_ax(ax, title=""):
    ax.axhline(1.0, color="#999999", lw=0.9, ls="--", zorder=0)
    ax.set_xlim(-3, 100)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xlabel("Time (h)", fontsize=8)
    ax.set_ylabel("Killing ratio\nTILs / Tumor only (norm. to 4h)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top","right"]].set_visible(False)


# ── Figure 1: per-experiment panels ──────────────────────────────────────────

def fig_per_experiment(all_dfs: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle(
        "Excess Killing Ratio — TILs vs Tumor Only, per patient\n"
        "ratio=1: no excess killing; >1: T-cell-induced killing",
        fontsize=10, fontweight="bold", y=1.03,
    )

    for ax, exp in zip(axes, EXPERIMENTS):
        df  = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        clr, mkr = exp["color"], exp["marker"]

        for grp, gstyle in GROUPS.items():
            r = compute_ratio(df, grp)
            if r.empty:
                continue
            x = r["hours_bin"].values
            y = r["ratio"].values
            mask = ~np.isnan(y)
            ax.plot(x[mask], y[mask],
                    color=clr, ls=gstyle["ls"], lw=gstyle["lw"],
                    alpha=gstyle["alpha"],
                    marker=mkr if grp == "tumor_plus_tils_10_1" else "",
                    ms=5, zorder=gstyle["zorder"],
                    label=gstyle["label"])

        style_ax(ax, title=exp["id"])
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"excess_killing_tpk_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 2: 3 patients overlaid, TIL 10:1 only ─────────────────────────────

def fig_overlay(all_dfs: dict) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 4.5))
    fig.suptitle(
        "Excess Killing Ratio — 3 Patients Overlaid",
        fontsize=10, fontweight="bold",
    )

    for exp in EXPERIMENTS:
        df = all_dfs.get(exp["id"])
        if df is None or df.empty:
            continue
        r = compute_ratio(df, "tumor_plus_tils_10_1")
        if r.empty:
            continue
        x = r["hours_bin"].values
        y = r["ratio"].values
        mask = ~np.isnan(y)
        ax.plot(x[mask], y[mask],
                color=exp["color"], ls="-", lw=2.0,
                marker=exp["marker"], ms=5,
                label=exp["id"], zorder=3)

    style_ax(ax, title="")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left",
              title="Patient", title_fontsize=7.5)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"excess_killing_tpk_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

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

    fig_per_experiment(all_dfs)
    fig_overlay(all_dfs)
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
