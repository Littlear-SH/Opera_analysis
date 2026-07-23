#!/usr/bin/env python3
"""
plot_nfat_bars.py
=================
Compare BLM-wt vs BLM-gp100 co-cultured with TCR-NFAT T cells.

Key biological question
-----------------------
Does the gp100-specific TCR confer selective killing / activation / migration
toward BLM-gp100 (gp100+) over BLM-wt (gp100−)?

Only TCR-NFAT T-cell wells are used (columns c06–c09).
Mock T-cell wells (c02–c05) are excluded.

Figures
-------
nfat_BLM_comparison.pdf/png
    4-metric combined: tumour death | NFAT activation | infiltration | migration
    Rows = timepoint snapshots; columns = metrics.
    Bars: BLM_wt (grey) vs BLM_gp100 (red).
"""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

# ── paths ─────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── constants ─────────────────────────────────────────────────────────────────
NFAT_COLS = {"c06", "c07", "c08", "c09"}   # TCR-NFAT T-cell wells only

COMPARE   = ["BLM_wt", "BLM_gp100"]        # x-axis groups
COLORS    = {"BLM_wt": "#888888", "BLM_gp100": "#E63946"}
SNAPS       = [12, 24, 48, 72, 96]          # display labels (nominal)
SNAP_TOL    = 6.0                           # tolerance to match actual timepoints


# ── helpers ───────────────────────────────────────────────────────────────────

def is_nfat_well(pos: str) -> bool:
    col = re.search(r"c(\d+)", pos)
    return bool(col and f"c{int(col.group(1)):02d}" in NFAT_COLS)


def get_snap(df: pd.DataFrame, target_h: float, tol: float = SNAP_TOL) -> pd.DataFrame:
    sub = df[(df["hours"] - target_h).abs() <= tol].copy()
    if sub.empty:
        return sub
    sub["_d"] = (sub["hours"] - target_h).abs()
    return (sub.sort_values("_d")
               .drop_duplicates(subset=["position"])
               .drop(columns=["_d"]))


def draw_bar_pair(ax, vals_wt, vals_gp100, ref_line=None, ylabel=""):
    """Two bars: BLM_wt (x=0) and BLM_gp100 (x=1)."""
    rng = np.random.default_rng(42)
    for xi, (vals, grp) in enumerate([(vals_wt, "BLM_wt"), (vals_gp100, "BLM_gp100")]):
        v = np.array([x for x in (vals or []) if not np.isnan(x)])
        if len(v) == 0:
            continue
        mean = v.mean()
        se   = float(scipy_sem(v)) if len(v) > 1 else 0.0
        ax.bar(xi, mean, width=0.65, color=COLORS[grp], alpha=0.82,
               edgecolor="white", linewidth=0.5, zorder=2)
        ax.errorbar(xi, mean, yerr=se, fmt="none",
                    color="black", capsize=3, lw=1.2, zorder=3)
        jit = rng.uniform(-0.12, 0.12, len(v))
        ax.scatter(xi + jit, v, s=20, color=COLORS[grp],
                   edgecolors="white", linewidths=0.4, alpha=0.85, zorder=4)
    if ref_line is not None:
        ax.axhline(ref_line, color="#aaa", lw=0.8, ls="--", zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["BLM-wt", "BLM-gp100"], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.6, 1.6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)


# ── load & filter datasets ────────────────────────────────────────────────────

def load_death() -> pd.DataFrame:
    df = pd.read_csv(ADIR / "tumor_death_metrics.csv")
    df = df[df["position"].apply(is_nfat_well)]
    df = df[df["row_group"].isin(COMPARE)]
    # Use death per current tumour area (avoids confound with tumour growth rate)
    df["death_per_curr"] = (df["death_intensity_sum"]
                            / df["tumor_area_px"].replace(0, np.nan))
    base = (df[df["hours"] < 1]
            .groupby("position")["death_per_curr"]
            .mean().rename("base0"))
    df = df.join(base, on="position")
    df["death_norm"] = df["death_per_curr"] / df["base0"]
    return df


def load_residence() -> pd.DataFrame:
    df = pd.read_csv(ADIR / "tcell_residence_metrics.csv")
    df = df[df["position"].apply(is_nfat_well)]
    return df[df["row_group"].isin(COMPARE)]


def load_migration() -> pd.DataFrame:
    for name in ("tcell_migration_metrics_v3.csv",
                 "tcell_migration_metrics.csv"):
        p = ADIR / name
        if p.exists():
            df = pd.read_csv(p)
            df = df[df["position"].apply(is_nfat_well)]
            return df[df["row_group"].isin(COMPARE)]
    return pd.DataFrame()


def load_nfat() -> pd.DataFrame:
    p = ADIR / "nfat_activation_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df = df[df["position"].apply(is_nfat_well)]
    return df[df["row_group"].isin(COMPARE)]


# ── combined figure ───────────────────────────────────────────────────────────
# Layout: 3 rows (timepoints) × 4 columns (metrics).
# Each subplot: 2 bars — BLM-wt (grey) vs BLM-gp100 (red).
# Only TCR-NFAT T-cell wells (c06–c09).
# ─────────────────────────────────────────────────────────────────────────────

def fig_combined():
    df_death = load_death()
    df_res   = load_residence()
    df_mig   = load_migration()
    df_nfat  = load_nfat()

    mig_col = ("density_ratio" if not df_mig.empty and "density_ratio" in df_mig.columns
               else (df_mig.select_dtypes("number").columns[2]
                     if not df_mig.empty else None))

    # ── Figure A: NFAT activation by spatial zone ──────────────────────────
    # Layout: 1 row × 3 zone panels.
    # Each panel: grouped bars — left group = BLM-wt, right group = BLM-gp100.
    # Within each group: 3 bars for 12 h / 24 h / 48 h (light → dark blue).
    # ─────────────────────────────────────────────────────────────────────────
    nfat_zones = [
        ("Inside tumour",  "nfat_act_sum_inside"),
        ("Peri-tumoral",   "nfat_act_sum_peritumoral"),
        ("Distal",         "nfat_act_sum_distal"),
    ]
    nfat_zones = [(lbl, col) for lbl, col in nfat_zones
                  if not df_nfat.empty and col in df_nfat.columns]

    if nfat_zones:
        TP_COLORS     = {12: "#AECBFA", 24: "#4285F4", 48: "#1A3A6B",
                         72: "#0D2240", 96: "#050E1A"}
        GROUP_CENTRES = [0.0, 1.2]
        GROUP_LABELS  = ["BLM-wt", "BLM-gp100"]
        GROUP_KEYS    = ["BLM_wt", "BLM_gp100"]
        n_tp  = len(SNAPS)
        BAR_W = 0.25
        offsets = np.linspace(-(n_tp - 1) * BAR_W / 2,
                               (n_tp - 1) * BAR_W / 2, n_tp)
        rng = np.random.default_rng(42)

        # ── compute shared y-axis max across all three zones ──────────────
        all_vals = []
        for _, col in nfat_zones:
            for grp in GROUP_KEYS:
                for snap in SNAPS:
                    sub = get_snap(df_nfat[df_nfat["row_group"] == grp], snap)
                    v   = sub[col].dropna().values if not sub.empty else np.array([])
                    if len(v) > 0:
                        all_vals.append(v.mean() + (scipy_sem(v) if len(v) > 1 else 0))
        y_max = max(all_vals) * 1.15 if all_vals else 1.0

        fig_a, axes_a = plt.subplots(
            1, len(nfat_zones),
            figsize=(4.2 * len(nfat_zones), 4.5),
            gridspec_kw={"wspace": 0.35},
            squeeze=False,
        )
        fig_a.suptitle(
            "NFAT Activation by Spatial Zone  ·  BLM-wt vs BLM-gp100  ·  TCR-NFAT T cells",
            fontsize=11, fontweight="bold", y=1.02,
        )

        for ci, (title, col) in enumerate(nfat_zones):
            ax = axes_a[0][ci]
            ax.set_title(title, fontsize=9, fontweight="bold")

            for gi, (gc, grp) in enumerate(zip(GROUP_CENTRES, GROUP_KEYS)):
                for ti, snap in enumerate(SNAPS):
                    sub = get_snap(df_nfat[df_nfat["row_group"] == grp], snap)
                    v   = sub[col].dropna().values if not sub.empty else np.array([])
                    x   = gc + offsets[ti]
                    clr = TP_COLORS[snap]
                    lbl = f"{snap} h" if gi == 0 else "_nolegend_"
                    if len(v) > 0:
                        mean = v.mean()
                        se   = float(scipy_sem(v)) if len(v) > 1 else 0.0
                        ax.bar(x, mean, width=BAR_W * 0.85, color=clr, alpha=0.90,
                               edgecolor="white", linewidth=0.4, zorder=2, label=lbl)
                        ax.errorbar(x, mean, yerr=se, fmt="none",
                                    color="black", capsize=2.5, lw=1.0, zorder=3)
                        jit = rng.uniform(-BAR_W * 0.2, BAR_W * 0.2, len(v))
                        ax.scatter(x + jit, v, s=16, color=clr,
                                   edgecolors="white", linewidths=0.3, alpha=0.9, zorder=4)

            ax.set_xticks(GROUP_CENTRES)
            ax.set_xticklabels(GROUP_LABELS, fontsize=9)
            ax.set_xlim(GROUP_CENTRES[0] - 0.55, GROUP_CENTRES[-1] + 0.55)
            ax.set_ylim(0, y_max)               # ← shared scale
            ax.tick_params(axis="y", labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
            # y-label only on leftmost panel
            if ci == 0:
                ax.set_ylabel("NFAT act. pixel sum", fontsize=8)
            else:
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelleft=False)

            # Shade groups
            for gi, gc in enumerate(GROUP_CENTRES):
                shade = "#f5f5f5" if gi % 2 == 0 else "#eeeeee"
                ax.axvspan(gc - 0.50, gc + 0.50, color=shade, zorder=0, alpha=0.6)

        # Shared legend on first panel
        axes_a[0][0].legend(fontsize=8, frameon=False,
                            title="Timepoint", title_fontsize=8, loc="upper left")

        for ext in ("pdf", "png"):
            fig_a.savefig(OUTDIR / f"nfat_BLM_zones.{ext}", dpi=150, bbox_inches="tight")
            print(f"Saved nfat_BLM_zones.{ext}")
        plt.close(fig_a)

    # ── Figure B: death + infiltration + migration (3 metrics × 3 timepoints) ──
    other_metrics = [
        ("Tumour death\n(norm. to 0 h)",           df_death, "death_norm",      1.0),
        ("T-cell infiltration\n(inside_fraction)", df_res,   "inside_fraction", None),
        ("T-cell migration\n(density ratio)",      df_mig,   mig_col,           1.0),
    ]
    other_metrics = [(lbl, df, col, ref) for lbl, df, col, ref in other_metrics
                     if col and not df.empty and col in df.columns]

    fig_b, ax_b = plt.subplots(
        len(SNAPS), len(other_metrics),
        figsize=(3.8 * len(other_metrics), 3.5 * len(SNAPS)),
        gridspec_kw={"hspace": 0.55, "wspace": 0.45},
        squeeze=False,
    )
    fig_b.suptitle(
        "BLM-wt  vs  BLM-gp100  ·  TCR-NFAT T cells\n"
        "(grey = BLM-wt,  red = BLM-gp100;  bars = mean ± SEM;  dots = individual wells)",
        fontsize=11, fontweight="bold", y=1.02,
    )
    for ci, (lbl, *_) in enumerate(other_metrics):
        ax_b[0][ci].set_title(lbl, fontsize=9, fontweight="bold")
    for ri, snap in enumerate(SNAPS):
        for ci, (lbl, df, col, ref) in enumerate(other_metrics):
            ax = ax_b[ri][ci]
            sub = get_snap(df, snap)
            v_wt = sub[sub["row_group"] == "BLM_wt"][col].dropna().tolist()
            v_gp = sub[sub["row_group"] == "BLM_gp100"][col].dropna().tolist()
            draw_bar_pair(ax, v_wt, v_gp, ref_line=ref,
                          ylabel=f"{snap} h" if ci == 0 else "")
    for ext in ("pdf", "png"):
        fig_b.savefig(OUTDIR / f"nfat_BLM_comparison.{ext}", dpi=150, bbox_inches="tight")
        print(f"Saved nfat_BLM_comparison.{ext}")
    plt.close(fig_b)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    fig_combined()
    print("\nDone.")


if __name__ == "__main__":
    main()
