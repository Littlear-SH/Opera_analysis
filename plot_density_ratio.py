#!/usr/bin/env python3
"""
Density Ratio plots — D_toward / D_away

Ratio = 1 → random distribution
Ratio > 1 → T cells enriched toward tumour
Ratio < 1 → T cells depleted toward tumour (away from tumour)

Generates:
  TPK patients:
    density_ratio_overlay.png   — 3 patients overlaid
    density_ratio_per_exp.png   — 1 panel per patient

  Cell lines (mock vs TCR-T, figsize 6×4 each):
    density_ratio_MM231.png
    density_ratio_BLM.png
    density_ratio_cellline_overlay.png  — both cell lines overlaid (TCR-T only)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

# ── Paths ─────────────────────────────────────────────────────────────────────
TPK_BASE = Path(__file__).parent.parent
CL_BASE  = TPK_BASE.parent / "cell line"
TPK_OUTDIR = TPK_BASE / "Figure"
CL_OUTDIR  = CL_BASE  / "Figure" / "comparison"
TPK_OUTDIR.mkdir(parents=True, exist_ok=True)
CL_OUTDIR.mkdir(parents=True, exist_ok=True)

# ── TPK experiment config ─────────────────────────────────────────────────────
TPK_EXPERIMENTS = [
    {"id": "Patient #1", "label": "Patient #1 (TPK039)",
     "path": TPK_BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "color": "#457B9D", "marker": "s"},
    {"id": "Patient #2", "label": "Patient #2 (TPK072)",
     "path": TPK_BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "color": "#2A9D8F", "marker": "^"},
    {"id": "Patient #3", "label": "Patient #3 (TPK077)",
     "path": TPK_BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "color": "#E63946", "marker": "o"},
]

# ── Cell line config ──────────────────────────────────────────────────────────
CL_EXPERIMENTS = [
    {"id": "MM231", "label": "MM231-ROPN1",
     "path": CL_BASE / "250917 MM231 co-culture SH" / "analysis_output",
     "color": "#E76F51", "marker": "D"},
    {"id": "BLM",   "label": "BLM-gp100",
     "path": CL_BASE / "251114 BLM co-culture PB SH" / "analysis_output_full_1788",
     "color": "#8338EC", "marker": "P"},
]

BIN_EDGES_TPK = [0,2,6,10,14,18,22,26,30,34,38,42,46,60,84,110,130]
VALID_HOURS_CL = [0,4,8,12,16,20,24,28,32,36,40,44,48]
MAX_HOURS_CL   = 50.0

# ── Helpers ───────────────────────────────────────────────────────────────────

def bin_hour_tpk(h):
    centres = [(BIN_EDGES_TPK[i]+BIN_EDGES_TPK[i+1])/2
               for i in range(len(BIN_EDGES_TPK)-1)]
    return min(centres, key=lambda c: abs(c-h))


def snap_hour_cl(h):
    nearest = min(VALID_HOURS_CL, key=lambda v: abs(v-h))
    return float(nearest) if abs(nearest-h) <= 2.5 else float("nan")


def summarise(df, hours_col="hours_bin", metric="density_ratio"):
    recs = []
    for hb, g in df.groupby(hours_col):
        vals = g[metric].dropna()
        recs.append({"hours_bin": hb,
                     "mean": vals.mean() if len(vals) else np.nan,
                     "sem":  float(scipy_sem(vals)) if len(vals)>1 else 0.0})
    return pd.DataFrame(recs).sort_values("hours_bin")


def plot_line(ax, smry, color, marker, label, lw=2.0, ls="-", alpha=1.0):
    if smry.empty or smry["mean"].isna().all():
        return
    x = smry["hours_bin"].values.astype(float)
    y = smry["mean"].values
    e = smry["sem"].values
    mask = ~np.isnan(y)
    ax.plot(x[mask], y[mask], color=color, lw=lw, ls=ls,
            marker=marker, ms=5, label=label, alpha=alpha)
    ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                    color=color, alpha=0.12)


def style_ax(ax, xlim, ylim=None, ylabel="Density Ratio\n(D_toward / D_away)"):
    ax.axhline(1.0, color="#999", lw=0.9, ls="--", zorder=0)
    ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("Time (h)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[["top","right"]].set_visible(False)


# ══════════════════════════════════════════════════════════════════════════════
# TPK PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def load_tpk(exp):
    p = exp["path"] / "migration_enhanced_10_1.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["hours_bin"] = df["hours"].apply(bin_hour_tpk)
    return df


def plot_tpk_overlay():
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    fig.suptitle("Density Ratio — 3 Patients Overlaid",
                 fontsize=10, fontweight="bold")

    for exp in TPK_EXPERIMENTS:
        df = load_tpk(exp)
        if df.empty:
            continue
        smry = summarise(df)
        plot_line(ax, smry, exp["color"], exp["marker"], exp["id"])

    style_ax(ax, xlim=(-3, 100))
    ax.legend(fontsize=8, frameon=False, loc="upper left",
              title="Patient", title_fontsize=8)

    for ext in ("pdf","png"):
        p = TPK_OUTDIR / f"density_ratio_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


def plot_tpk_per_exp():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2),
                             gridspec_kw={"wspace": 0.38})
    fig.suptitle("Density Ratio — Per Patient",
                 fontsize=10, fontweight="bold", y=1.03)

    for ax, exp in zip(axes, TPK_EXPERIMENTS):
        df = load_tpk(exp)
        if df.empty:
            continue
        smry = summarise(df)
        plot_line(ax, smry, exp["color"], exp["marker"], exp["id"])
        style_ax(ax, xlim=(-3, 100))
        ax.set_title(exp["id"], fontsize=9, fontweight="bold")
        ax.legend(fontsize=7, frameon=False)

    for ext in ("pdf","png"):
        p = TPK_OUTDIR / f"density_ratio_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# CELL LINE PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def load_cl(exp):
    p = exp["path"] / "migration_enhanced_cellline.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["hours"] <= MAX_HOURS_CL].copy()
    df["hours_bin"] = df["hours"].apply(snap_hour_cl)
    return df.dropna(subset=["hours_bin"])


def plot_cl_per_exp():
    """One figure per cell line (figsize 6×4), mock vs TCR-T density ratio."""
    for exp in CL_EXPERIMENTS:
        df = load_cl(exp)
        if df.empty:
            print(f"[WARN] No data for {exp['id']}")
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        for cond, style in [
            ("tcr",  dict(lw=2.0, ls="-",  alpha=1.0,  label="TCR T cells")),
            ("mock", dict(lw=1.4, ls="--", alpha=0.75, label="Mock T cells")),
        ]:
            sub = df[df["condition"] == cond]
            smry = summarise(sub)
            plot_line(ax, smry, exp["color"],
                      exp["marker"] if cond=="tcr" else "",
                      **style)

        style_ax(ax, xlim=(-2, MAX_HOURS_CL+2))
        ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()

        for ext in ("pdf","png"):
            p = CL_OUTDIR / f"density_ratio_{exp['id']}.{ext}"
            fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
        plt.close(fig)


def plot_cl_overlay():
    """Both cell lines on one axis (TCR-T only), for cross-cell-line comparison."""
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.suptitle("Density Ratio — MM231 & BLM (TCR T cells)",
                 fontsize=10, fontweight="bold")

    for exp in CL_EXPERIMENTS:
        df = load_cl(exp)
        if df.empty:
            continue
        sub  = df[df["condition"] == "tcr"]
        smry = summarise(sub)
        plot_line(ax, smry, exp["color"], exp["marker"], exp["label"])

    style_ax(ax, xlim=(-2, MAX_HOURS_CL+2))
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    for ext in ("pdf","png"):
        p = CL_OUTDIR / f"density_ratio_cellline_overlay.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== TPK patients ===")
    plot_tpk_overlay()
    plot_tpk_per_exp()

    print("\n=== Cell lines ===")
    plot_cl_per_exp()
    plot_cl_overlay()

    print("\nDone.")
