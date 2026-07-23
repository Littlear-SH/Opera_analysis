#!/usr/bin/env python3
"""
plot_nfat_full_analysis.py
==========================
Comprehensive multi-signal analysis: migration × infiltration × killing × NFAT activation.

Figure 1 — Pairwise correlation matrix (scatter matrix)
  All 5 key metrics, coloured by group.
  Diagonal = KDE per group; off-diagonal = scatter + Pearson r.
  Points shaped by timepoint bracket (early 0–24h / mid 24–48h / late 48–96h).

Figure 2 — Pearson r heatmap
  5×5 correlation matrix per group.
  Separate panels for BLM and MM231 families.
  Mask: cells without ≥4 valid paired observations.

Figure 3 — Mock vs NFAT T-cell comparison
  For each group: migration, infiltration, killing in Mock vs TCR-NFAT wells.
  Shows how much of the response is specific to T-cell activation.

Figure 4 — Temporal lead/lag analysis
  For BLM-gp100 and MM231-ROPN1 (the responder groups):
  Cross-correlation between each pair of metrics across the 6 timepoints.

Outputs
-------
nfat_full_pairplot_{BLM,MM231}.png
nfat_full_rheatmap.png
nfat_full_mock_vs_nfat.png
nfat_full_leadlag.png
"""
from __future__ import annotations
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter1d

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

NFAT_COLS = {"c06", "c07", "c08", "c09"}
MOCK_COLS  = {"c02", "c03", "c04", "c05"}

GROUP_STYLE = {
    "BLM_wt":     ("#999999", "BLM-wt",     "o"),
    "BLM_gp100":  ("#E63946", "BLM-gp100",  "^"),
    "MM231_wt":   ("#457B9D", "MM231-wt",   "s"),
    "MM231_ROPN1":("#2A9D8F", "MM231-ROPN1","D"),
}
COMPARE_GROUPS = {
    "BLM":   ["BLM_wt", "BLM_gp100"],
    "MM231": ["MM231_wt", "MM231_ROPN1"],
}
# responder groups for lead-lag analysis
RESPONDERS = ["BLM_gp100", "MM231_ROPN1"]

TP_PHASE = {(0, 24): "early", (24, 48): "mid", (48, 110): "late"}


def pos_col(pos: str) -> str | None:
    m = re.search(r"c(\d+)", pos)
    return f"c{int(m.group(1)):02d}" if m else None


def is_nfat_well(pos: str) -> bool:
    return pos_col(pos) in NFAT_COLS


def is_mock_well(pos: str) -> bool:
    return pos_col(pos) in MOCK_COLS


def phase(h: float) -> str:
    for (lo, hi), p in TP_PHASE.items():
        if lo <= h < hi:
            return p
    return "late"


# ── data loaders ───────────────────────────────────────────────────────────────
# NOTE: The NFAT csv stores hours rounded to 2 dp (e.g. 10.95), whereas the
# death/residence/migration csvs store full-precision hours (10.9542...).
# We merge on position + row_group + a rounded key (h1dp) to avoid NaN flood.

def _add_hkey(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["_hkey"] = df["hours"].round(1)
    return df

MERGE_KEY = ["position", "row_group", "_hkey"]


def load_nfat(nfat_only: bool = True) -> pd.DataFrame:
    p = ADIR / "nfat_activation_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if nfat_only:
        df = df[df["position"].apply(is_nfat_well)].copy()
    denom = df["nfat_act_sum_distal"].replace(0, np.nan)
    df["nfat_selectivity"] = df["nfat_act_sum_inside"] / denom
    df["nfat_inside_norm"] = df["nfat_act_sum_inside"]
    return _add_hkey(df)


def load_death() -> pd.DataFrame:
    p = ADIR / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    base = (df[df["hours"] < 1]
            .groupby("position")["death_sum_per_0h_area"]
            .mean().rename("base0"))
    df = df.join(base, on="position")
    df["killing"]      = df["death_sum_per_0h_area"] / df["base0"]
    df["tumor_shrink"] = 1 - df["tumor_area_fraction"].clip(0, 1)
    return _add_hkey(df[["position", "row_group", "hours", "killing", "tumor_shrink"]])


def load_residence() -> pd.DataFrame:
    p = ADIR / "tcell_residence_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    cols = ["position", "row_group", "hours", "inside_fraction", "inside_density"]
    return _add_hkey(df[cols])


def load_migration() -> pd.DataFrame:
    p = ADIR / "tcell_migration_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    keep = ["position", "row_group", "hours"] + [
        c for c in ["density_ratio", "between_density"] if c in df.columns
    ]
    return _add_hkey(df[keep])


def merge_all(nfat_only: bool = True) -> pd.DataFrame:
    n = load_nfat(nfat_only)
    if n.empty:
        raise FileNotFoundError("nfat_activation_metrics.csv not found")

    base = n[MERGE_KEY + ["hours", "nfat_inside_norm", "nfat_selectivity"]].copy()
    for df_extra in [load_death(), load_residence(), load_migration()]:
        if df_extra.empty:
            continue
        # Drop full-precision hours from extra (keep NFAT csv hours as canonical)
        drop = [c for c in ["hours"] if c in df_extra.columns]
        base = base.merge(df_extra.drop(columns=drop), on=MERGE_KEY, how="left")
    base["phase"] = base["hours"].apply(phase)
    return base


# ── Figure 1: scatter matrix (pairplot) ───────────────────────────────────────

PAIRPLOT_METRICS = [
    ("nfat_inside_norm",  "NFAT activation\n(Σ px·ADU inside)"),
    ("nfat_selectivity",  "NFAT selectivity\n(inside / distal ratio)"),
    ("inside_fraction",   "Infiltration\n(fraction inside, 0–1)"),
    ("density_ratio",     "Migration\n(near-tumour / distal ratio)"),
    ("killing",           "Tumour killing\n(fold-change vs 0 h)"),
]

PHASE_MARKER = {"early": "o", "mid": "s", "late": "^"}
PHASE_SIZE   = {"early": 28, "mid": 40, "late": 52}


def _safe_r(x, y):
    mask = ~(np.isnan(x) | np.isnan(y))
    if mask.sum() < 4:
        return np.nan, np.nan
    if x[mask].std() == 0 or y[mask].std() == 0:
        return np.nan, np.nan
    return pearsonr(x[mask], y[mask])


def plot_pairplot(family: str, grp_keys: list, df: pd.DataFrame):
    df_f = df[df["row_group"].isin(grp_keys)].copy()

    metrics  = [(col, lbl) for col, lbl in PAIRPLOT_METRICS if col in df_f.columns]
    n = len(metrics)
    if n < 2:
        return

    fig, axes = plt.subplots(n, n, figsize=(2.6 * n, 2.4 * n),
                             gridspec_kw={"hspace": 0.08, "wspace": 0.08})
    fig.suptitle(
        f"Signal correlation matrix — {family}  ·  TCR-NFAT wells",
        fontsize=10, fontweight="bold", y=1.01,
    )

    for ri, (ycol, ylbl) in enumerate(metrics):
        for ci, (xcol, xlbl) in enumerate(metrics):
            ax = axes[ri, ci]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)

            if ri == ci:
                # Diagonal: KDE per group
                for gk in grp_keys:
                    c, _, _ = GROUP_STYLE[gk]
                    vals = df_f[df_f["row_group"] == gk][xcol].dropna()
                    if len(vals) >= 3:
                        from scipy.stats import gaussian_kde
                        try:
                            kde = gaussian_kde(vals, bw_method=0.5)
                            xs = np.linspace(vals.min(), vals.max(), 100)
                            ax.fill_between(xs, kde(xs), alpha=0.25, color=c)
                            ax.plot(xs, kde(xs), color=c, lw=1.2)
                        except Exception:
                            ax.hist(vals, bins=8, color=c, alpha=0.4, density=True)
                if ri == 0:
                    ax.set_title(xlbl, fontsize=6.5, pad=3)
            elif ri > ci:
                # Lower triangle: scatter
                for gk in grp_keys:
                    c, lbl, _ = GROUP_STYLE[gk]
                    sub = df_f[df_f["row_group"] == gk][[xcol, ycol, "phase"]].dropna()
                    for ph, mk in PHASE_MARKER.items():
                        pts = sub[sub["phase"] == ph]
                        if pts.empty:
                            continue
                        ax.scatter(pts[xcol], pts[ycol],
                                   color=c, marker=mk,
                                   s=PHASE_SIZE[ph], alpha=0.75,
                                   linewidths=0.3, edgecolors="white", zorder=3)

                # Aggregate Pearson r across all groups in family
                all_x = df_f[xcol].values.astype(float)
                all_y = df_f[ycol].values.astype(float)
                r, p = _safe_r(all_x, all_y)
                if not np.isnan(r):
                    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                    color_r = "#C0392B" if abs(r) > 0.5 else ("#555" if abs(r) > 0.3 else "#aaa")
                    ax.text(0.05, 0.93, f"r={r:.2f}{sig}",
                            transform=ax.transAxes, fontsize=6,
                            color=color_r, va="top")
            else:
                # Upper triangle: per-group r values
                for i, gk in enumerate(grp_keys):
                    c, lbl, _ = GROUP_STYLE[gk]
                    sub = df_f[df_f["row_group"] == gk]
                    x, y = sub[xcol].values.astype(float), sub[ycol].values.astype(float)
                    r, p = _safe_r(x, y)
                    if not np.isnan(r):
                        sig = "*" if p < 0.05 else ""
                        ax.text(0.5, 0.65 - i * 0.28,
                                f"{lbl.split('-')[1] if '-' in lbl else lbl}: r={r:.2f}{sig}",
                                transform=ax.transAxes, fontsize=5.5,
                                color=c, ha="center", va="center")
                ax.set_facecolor("#f8f8f8")

    # Axis labels on edges
    for ci, (col, lbl) in enumerate(metrics):
        axes[-1, ci].set_xlabel(lbl, fontsize=6.5, labelpad=2)
    for ri, (col, lbl) in enumerate(metrics):
        axes[ri, 0].set_ylabel(lbl, fontsize=6.5, labelpad=2)

    # Legend (group + phase)
    legend_elems = []
    for gk in grp_keys:
        c, lbl, _ = GROUP_STYLE[gk]
        legend_elems.append(Line2D([0],[0], marker="o", color="w",
                                   markerfacecolor=c, ms=6, label=lbl))
    legend_elems += [
        Line2D([0],[0], marker="o", color="#666", ms=5, label="early (0–24h)", linestyle="None"),
        Line2D([0],[0], marker="s", color="#666", ms=5, label="mid (24–48h)", linestyle="None"),
        Line2D([0],[0], marker="^", color="#666", ms=5, label="late (48–96h)", linestyle="None"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=len(grp_keys) + 3,
               fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.03))

    fname = f"nfat_full_pairplot_{family}"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=160, bbox_inches="tight")
    print(f"Saved {fname}.png")
    plt.close(fig)


# ── Figure 2: Pearson r heatmap ───────────────────────────────────────────────

HEATMAP_METRICS = [
    ("nfat_inside_norm",  "NFAT act.\n(Σ ADU)"),
    ("nfat_selectivity",  "NFAT select.\n(in/distal)"),
    ("inside_fraction",   "Infiltration\n(frac. 0–1)"),
    ("density_ratio",     "Migration\n(density ratio)"),
    ("killing",           "Killing\n(fold-change)"),
]


def _stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


def plot_rheatmap(df: pd.DataFrame):
    groups = list(GROUP_STYLE.keys())
    metrics = [(col, lbl) for col, lbl in HEATMAP_METRICS if col in df.columns]
    n_m = len(metrics)
    cols = [col for col, _ in metrics]
    lbls = [lbl for _, lbl in metrics]

    fig, axes = plt.subplots(2, 2, figsize=(4.2 * 2, 4.0 * 2),
                              gridspec_kw={"hspace": 0.45, "wspace": 0.42})
    axes = axes.ravel()
    fig.suptitle("Pearson r between signals per group  ·  TCR-NFAT wells\n"
                 "Colour: r value  ·  *p<0.05  **p<0.01  ***p<0.001  "
                 "·  grey = not significant",
                 fontsize=10, fontweight="bold", y=1.02)

    for ax, gk in zip(axes, groups):
        color, lbl, _ = GROUP_STYLE[gk]
        sub = df[df["row_group"] == gk][cols].copy()

        R = np.full((n_m, n_m), np.nan)
        P = np.full((n_m, n_m), np.nan)
        N = np.full((n_m, n_m), 0, dtype=int)

        for i, c1 in enumerate(cols):
            for j, c2 in enumerate(cols):
                if i == j:
                    R[i, j] = 1.0
                    P[i, j] = 0.0
                elif i < j:
                    r, p = _safe_r(sub[c1].values.astype(float),
                                   sub[c2].values.astype(float))
                    mask = ~(np.isnan(sub[c1].values) | np.isnan(sub[c2].values))
                    R[i, j] = R[j, i] = r
                    P[i, j] = P[j, i] = p
                    N[i, j] = N[j, i] = int(mask.sum())

        # Base heatmap — all cells, desaturated for non-significant
        # Draw significant cells in full colour, non-significant in grey overlay
        im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", alpha=1.0)

        # Grey overlay mask for non-significant cells
        grey_mask = np.zeros((*R.shape, 4), dtype=float)  # RGBA
        for i in range(n_m):
            for j in range(n_m):
                if i == j:
                    continue
                p_val = P[i, j]
                if np.isnan(p_val) or p_val >= 0.05:
                    grey_mask[i, j] = [0.82, 0.82, 0.82, 0.80]  # grey, 80% opacity
        ax.imshow(grey_mask, aspect="auto", interpolation="none")

        ax.set_xticks(range(n_m))
        ax.set_xticklabels(lbls, fontsize=7, rotation=40, ha="right")
        ax.set_yticks(range(n_m))
        ax.set_yticklabels(lbls, fontsize=7)

        # Group title with sample size annotation
        n_obs = int(np.nanmedian(N[N > 0])) if (N > 0).any() else 0
        ax.set_title(f"{lbl}  (n≈{n_obs})",
                     fontsize=9, fontweight="bold", color=color, pad=6)

        # Annotate each cell
        for i in range(n_m):
            for j in range(n_m):
                r_val = R[i, j]
                p_val = P[i, j]
                if np.isnan(r_val):
                    ax.text(j, i, "–", ha="center", va="center",
                            fontsize=8, color="#999")
                    continue

                sig = _stars(p_val) if not np.isnan(p_val) else ""
                is_sig = sig != ""
                is_diag = (i == j)

                if is_diag:
                    txt_col = "white" if abs(r_val) > 0.65 else "#333"
                    ax.text(j, i, "1.00", ha="center", va="center",
                            fontsize=7, color=txt_col, fontweight="bold")
                elif is_sig:
                    # Significant: r value + stars (two lines)
                    txt_col = "white" if abs(r_val) > 0.65 else "#111"
                    ax.text(j, i - 0.15, f"{r_val:.2f}", ha="center", va="center",
                            fontsize=7, color=txt_col, fontweight="bold")
                    ax.text(j, i + 0.30, sig, ha="center", va="center",
                            fontsize=7.5, color=txt_col, fontweight="bold")
                else:
                    # Non-significant: greyed out r + "ns"
                    ax.text(j, i - 0.12, f"{r_val:.2f}", ha="center", va="center",
                            fontsize=6, color="#555")
                    ax.text(j, i + 0.28, "ns", ha="center", va="center",
                            fontsize=6, color="#777")

        plt.colorbar(im, ax=ax, shrink=0.82, label="Pearson r", pad=0.02)

    fname = "nfat_full_rheatmap"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=180, bbox_inches="tight")
    print(f"Saved {fname}.png")
    plt.close(fig)


# ── Figure 3: Mock vs NFAT T-cell comparison ──────────────────────────────────

COMPARE_METRICS = [
    ("killing",         "Tumour killing\n(fold-change vs 0 h)"),
    ("inside_fraction", "T-cell infiltration\n(fraction inside tumour, 0–1)"),
    ("density_ratio",   "T-cell migration\n(near-tumour / distal density ratio)"),
]


def plot_mock_vs_nfat(df_nfat: pd.DataFrame, df_mock: pd.DataFrame):
    """Bar plot: Mock vs NFAT T-cell wells for each group and each metric."""
    groups = list(GROUP_STYLE.keys())
    metrics = [(col, lbl) for col, lbl in COMPARE_METRICS
               if col in df_nfat.columns and col in df_mock.columns]
    n_m = len(metrics)
    if n_m == 0:
        return

    # Use only timepoints ≥24h where differences are expected
    df_n = df_nfat[df_nfat["hours"] >= 24].copy()
    df_m = df_mock[df_mock["hours"] >= 24].copy()

    fig, axes = plt.subplots(1, n_m, figsize=(3.5 * n_m, 4.5),
                             gridspec_kw={"wspace": 0.45})
    if n_m == 1:
        axes = [axes]
    fig.suptitle(
        "Mock vs TCR-NFAT T cells (≥24h pooled)  ·  group comparison",
        fontsize=11, fontweight="bold", y=1.02,
    )

    x = np.arange(len(groups))
    w = 0.38

    for ax, (col, lbl) in zip(axes, metrics):
        for offset, (df, treat, hatch) in enumerate(
            [(df_n, "TCR-NFAT", ""), (df_m, "Mock", "//")]
        ):
            means, sems = [], []
            for gk in groups:
                vals = df[df["row_group"] == gk][col].dropna()
                means.append(vals.mean() if len(vals) else np.nan)
                sems.append(vals.sem() if len(vals) > 1 else 0)

            bars = ax.bar(x + (offset - 0.5) * w, means, w,
                          color=[GROUP_STYLE[g][0] for g in groups],
                          alpha=0.9 if treat == "TCR-NFAT" else 0.4,
                          hatch=hatch, edgecolor="white", linewidth=0.5,
                          label=treat, zorder=3)
            ax.errorbar(x + (offset - 0.5) * w, means, yerr=sems,
                        fmt="none", color="#333", capsize=3, lw=1.2, zorder=4)

        ax.set_xticks(x)
        ax.set_xticklabels([GROUP_STYLE[g][1] for g in groups],
                           rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(lbl, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        if ax is axes[0]:
            ax.legend(fontsize=8, frameon=False)

    fname = "nfat_full_mock_vs_nfat"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=160, bbox_inches="tight")
    print(f"Saved {fname}.png")
    plt.close(fig)


# ── Figure 4: temporal lead/lag (normalised time-course overlay) ───────────────

LEADLAG_METRICS = [
    ("nfat_inside_norm",  "NFAT activation",  "#E63946"),
    ("inside_fraction",   "Infiltration",     "#F4A261"),
    ("density_ratio",     "Migration",        "#2A9D8F"),
    ("killing",           "Killing",          "#264653"),
]


def plot_leadlag(df: pd.DataFrame):
    """Smooth normalised time-course for responder groups to show temporal ordering."""
    hrs = np.array([0, 11, 22.5, 46.8, 71, 95])

    n_resp = len(RESPONDERS)
    fig, axes = plt.subplots(1, n_resp, figsize=(5.5 * n_resp, 4.5),
                              gridspec_kw={"wspace": 0.3}, sharey=True)
    if n_resp == 1:
        axes = [axes]
    fig.suptitle(
        "Temporal ordering of signals in responder groups  ·  TCR-NFAT wells",
        fontsize=11, fontweight="bold", y=1.02,
    )

    for ax, gk in zip(axes, RESPONDERS):
        color, lbl, _ = GROUP_STYLE[gk]
        sub = df[df["row_group"] == gk]

        ax.set_title(lbl, fontsize=10, fontweight="bold", color=color)
        present_metrics = [(col, name, c) for col, name, c in LEADLAG_METRICS
                           if col in sub.columns]

        for col, name, mc in present_metrics:
            agg = sub.groupby("hours")[col].mean().reindex(hrs)
            vals = agg.values.astype(float)

            # Min-max normalise
            if np.all(np.isnan(vals)):
                continue
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            if hi > lo:
                vals_n = (vals - lo) / (hi - lo)
            else:
                vals_n = np.zeros_like(vals)

            # Plot raw points
            valid = ~np.isnan(vals_n)
            ax.scatter(hrs[valid], vals_n[valid], color=mc, s=35, zorder=4, alpha=0.9)

            # Smooth line through valid points only
            if valid.sum() >= 3:
                xs_v = hrs[valid]
                ys_v = vals_n[valid]
                xs_dense = np.linspace(xs_v.min(), xs_v.max(), 200)
                try:
                    from scipy.interpolate import make_interp_spline
                    spl = make_interp_spline(xs_v, ys_v, k=min(3, len(xs_v)-1))
                    ys_dense = spl(xs_dense).clip(0, 1)
                    ax.plot(xs_dense, ys_dense, color=mc, lw=2, alpha=0.85,
                            label=name, zorder=3)
                except Exception:
                    ax.plot(xs_v, ys_v, color=mc, lw=2, alpha=0.85,
                            label=name, zorder=3)

        ax.set_xlabel("Time (h)", fontsize=9)
        ax.set_xlim(-3, 100)
        ax.set_ylim(-0.08, 1.12)
        ax.set_xticks([0, 12, 24, 48, 72, 96])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

        if ax is axes[0]:
            ax.set_ylabel("Min–max normalised value", fontsize=9)
            ax.legend(fontsize=8, frameon=False, loc="upper left")

        # Shade mid phase lightly
        ax.axvspan(24, 48, alpha=0.05, color="#666")
        ax.axvline(24, color="#ddd", lw=0.8, ls="--", zorder=1)
        ax.axvline(48, color="#ddd", lw=0.8, ls="--", zorder=1)

    fname = "nfat_full_leadlag"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=160, bbox_inches="tight")
    print(f"Saved {fname}.png")
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    print("Loading data ...")
    df_nfat = merge_all(nfat_only=True)

    # Mock wells: no NFAT signal but same migration/killing/infiltration data
    key = ["position", "row_group", "hours"]
    n_mock = load_nfat(nfat_only=False)
    n_mock = n_mock[n_mock["position"].apply(is_mock_well)].copy()
    df_mock_base = n_mock[key + ["nfat_inside_norm"]].copy()
    for df_extra in [load_death(), load_residence(), load_migration()]:
        if not df_extra.empty:
            df_mock_base = df_mock_base.merge(df_extra, on=key, how="left")

    print(f"  NFAT wells: {len(df_nfat)} rows | Mock wells: {len(df_mock_base)} rows")

    print("\nFigure 1 — pairplot ...")
    for family, grp_keys in COMPARE_GROUPS.items():
        plot_pairplot(family, grp_keys, df_nfat)

    print("\nFigure 2 — r heatmap ...")
    plot_rheatmap(df_nfat)

    print("\nFigure 3 — Mock vs NFAT T-cell ...")
    plot_mock_vs_nfat(df_nfat, df_mock_base)

    print("\nFigure 4 — temporal lead/lag ...")
    plot_leadlag(df_nfat)

    print("\nDone.")


if __name__ == "__main__":
    main()
