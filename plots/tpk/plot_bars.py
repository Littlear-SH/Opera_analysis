#!/usr/bin/env python3
"""
Grouped bar charts — snapshot comparisons at key timepoints.

Figures generated
-----------------
bars_migration.pdf/.png
    density_ratio (V3) at 12 h and 24 h
    Layout: [Combined TPK (3 patients) | MM231 | BLM]

bars_infiltration.pdf/.png
    inside_fraction at 12 h and 24 h
    Layout: [Combined TPK (3 patients) | MM231 | BLM]

bars_death.pdf/.png
    normalised SYTOX (rel. 4 h baseline) at 48 / 72 / 96 / 120 h
    Layout: one column per experiment (5 columns)

All bars: x-axis tick labels show group names ("+TILs", "Mock", "ROPN1", …).
Individual well dots overlaid on each bar.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

# ── paths ──────────────────────────────────────────────────────────────────────
TPK_BASE = Path(__file__).parent.parent.parent.parent
CL_BASE  = TPK_BASE.parent / "cell line"
OUTDIR   = TPK_BASE / "Figure"
OUTDIR.mkdir(exist_ok=True)

VALID_HOURS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 72, 96, 120]


def get_snap(df: pd.DataFrame, target_h: float, tol: float = 5.0) -> pd.DataFrame:
    sub = df[(df["hours"] - target_h).abs() <= tol].copy()
    if sub.empty:
        return sub
    sub["_dist"] = (sub["hours"] - target_h).abs()
    return (sub.sort_values("_dist")
               .drop_duplicates(subset=["position", "row_group"])
               .drop(columns=["_dist"]))


# ── experiment registry ───────────────────────────────────────────────────────

EXPERIMENTS = [
    dict(
        id="TPK077", label="TPK077",
        color="#E63946", marker="o",
        death_path=TPK_BASE / "260116 TPK077 co-culture SH/analysis_output/tumor_death_metrics.csv",
        mig_path=TPK_BASE   / "260116 TPK077 co-culture SH/analysis_output/tcell_migration_metrics_v3.csv",
        inf_path=TPK_BASE   / "260116 TPK077 co-culture SH/analysis_output/tcell_residence_metrics.csv",
        inf_col="inside_fraction",
        exclude={"r02c03","r02c04","r04c02","r05c02","r05c03","r06c02"},
        death_groups=["only_tumor","tumor_plus_tils_10_1","tumor_plus_cisplatin"],
        mig_groups=["tumor_plus_tils_10_1"],
        inf_groups=["tumor_plus_tils_10_1"],
    ),
    dict(
        id="TPK039", label="TPK039",
        color="#457B9D", marker="s",
        death_path=TPK_BASE / "260123 TPK039 co-culture SH/analysis_output/tumor_death_metrics.csv",
        mig_path=TPK_BASE   / "260123 TPK039 co-culture SH/analysis_output/tcell_migration_metrics_v3.csv",
        inf_path=TPK_BASE   / "260123 TPK039 co-culture SH/analysis_output/tcell_residence_metrics.csv",
        inf_col="inside_fraction",
        exclude={"r06c07"},
        death_groups=["only_tumor","tumor_plus_tils_10_1","tumor_plus_cisplatin"],
        mig_groups=["tumor_plus_tils_10_1"],
        inf_groups=["tumor_plus_tils_10_1"],
    ),
    dict(
        id="TPK072", label="TPK072",
        color="#2A9D8F", marker="^",
        death_path=TPK_BASE / "260130 TPK072 co-culture SH/analysis_output/tumor_death_metrics.csv",
        mig_path=TPK_BASE   / "260130 TPK072 co-culture SH/analysis_output/tcell_migration_metrics_v3.csv",
        inf_path=TPK_BASE   / "260130 TPK072 co-culture SH/analysis_output/tcell_residence_metrics.csv",
        inf_col="inside_fraction",
        exclude=set(),
        death_groups=["only_tumor","tumor_plus_tils_10_1","tumor_plus_cisplatin"],
        mig_groups=["tumor_plus_tils_10_1"],
        inf_groups=["tumor_plus_tils_10_1"],
    ),
    dict(
        id="MM231", label="MM231",
        color="#457B9D", marker="o",
        death_path=CL_BASE / "250917 MM231 co-culture SH/analysis_output/tumor_death_metrics.csv",
        mig_path=CL_BASE   / "250917 MM231 co-culture SH/analysis_output/tcell_migration_metrics_v3.csv",
        inf_path=CL_BASE   / "250917 MM231 co-culture SH/analysis_output/tcell_counts.csv",
        inf_col="inside_fraction",
        exclude=set(),
        death_groups=["only_tumor","tumor_plus_mock_t_cell","tumor_plus_ropn1_t_cell"],
        mig_groups=["tumor_plus_mock_t_cell","tumor_plus_ropn1_t_cell"],
        inf_groups=["tumor_plus_mock_t_cell","tumor_plus_ropn1_t_cell"],
    ),
    dict(
        id="BLM", label="BLM",
        color="#E63946", marker="s",
        death_path=CL_BASE / "251114 BLM co-culture PB SH/analysis_output_full_1788/tumor_death_metrics.csv",
        mig_path=CL_BASE   / "251114 BLM co-culture PB SH/analysis_output_full_1788/tcell_migration_metrics_v3.csv",
        inf_path=CL_BASE   / "251114 BLM co-culture PB SH/analysis_output_full_1788/tcell_residence_metrics.csv",
        inf_col="inside_fraction",
        exclude=set(),
        death_groups=["only_tumor","tumor_plus_mock_t_cell","tumor_plus_gp100_t_cell"],
        mig_groups=["tumor_plus_mock_t_cell","tumor_plus_gp100_t_cell"],
        inf_groups=["tumor_plus_mock_t_cell","tumor_plus_gp100_t_cell"],
    ),
]

EXP_BY_ID = {e["id"]: e for e in EXPERIMENTS}
TPK_IDS   = ["TPK077", "TPK039", "TPK072"]

# x-axis tick labels and bar colours per group key
GROUP_STYLE = {
    "only_tumor":               dict(xlabel="Tumour\nonly",  color="#888888"),
    "tumor_plus_tils_10_1":     dict(xlabel="+TILs",         color="#E63946"),
    "tumor_plus_cisplatin":     dict(xlabel="Cisplatin",     color="#2A9D8F"),
    "tumor_plus_mock_t_cell":   dict(xlabel="Mock",          color="#457B9D"),
    "tumor_plus_ropn1_t_cell":  dict(xlabel="ROPN1",         color="#E63946"),
    "tumor_plus_gp100_t_cell":  dict(xlabel="GP100",         color="#E63946"),
}

REF_HOUR = 4.0


# ── data loaders ──────────────────────────────────────────────────────────────

def load_death(exp: dict) -> pd.DataFrame:
    p = exp["death_path"]
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    return df


def normalise_death(df: pd.DataFrame, group: str) -> pd.DataFrame:
    grp_df = df[df["row_group"] == group].copy()
    b4 = (grp_df[grp_df["hours"].between(REF_HOUR - 1.5, REF_HOUR + 1.5)]
          .groupby("position")["death_sum_per_0h_area"].mean())
    grp_df["base"] = grp_df["position"].map(b4)
    grp_df["norm"] = grp_df["death_sum_per_0h_area"] / grp_df["base"]
    return grp_df


def load_metric(exp: dict, key: str) -> pd.DataFrame:
    p = exp[f"{key}_path"]
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    if (key == "inf" and exp["inf_col"] == "inside_fraction"
            and "inside_fraction" not in df.columns
            and "component_count_inside" in df.columns):
        df["inside_fraction"] = (df["component_count_inside"]
                                 / df["total_components"].replace(0, np.nan))
    return df


# ── core drawing function ─────────────────────────────────────────────────────

def draw_bars(ax, positions: list, xlabels: list, vals_list: list,
              colors: list, bar_w: float = 0.65,
              ref_line: float | None = None) -> None:
    """
    Draw one bar per position, with SEM error bar and jittered well dots.
    x-axis tick labels are set from xlabels.
    """
    rng = np.random.default_rng(42)
    any_data = False

    for pos, xlabel, vals, clr in zip(positions, xlabels, vals_list, colors):
        v = np.array([x for x in (vals or []) if not np.isnan(x)])
        if len(v) == 0:
            continue
        any_data = True
        mean = v.mean()
        sem  = float(scipy_sem(v)) if len(v) > 1 else 0.0

        ax.bar(pos, mean, width=bar_w * 0.80, color=clr, alpha=0.80,
               edgecolor="white", linewidth=0.5, zorder=2)
        ax.errorbar(pos, mean, yerr=sem, fmt="none",
                    color="black", capsize=3, lw=1.2, zorder=3)
        jitter = rng.uniform(-bar_w * 0.15, bar_w * 0.15, len(v))
        ax.scatter(pos + jitter, v, s=18, color=clr, edgecolors="white",
                   linewidths=0.4, alpha=0.8, zorder=4)

    if not any_data:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes,
                ha="center", va="center", fontsize=7, color="grey")

    if ref_line is not None:
        ax.axhline(ref_line, color="#999", lw=0.8, ls="--", zorder=0)

    ax.set_xticks(positions)
    max_len = max((len(str(l)) for l in xlabels), default=0)
    rot = 30 if max_len > 8 else 0
    ax.set_xticklabels(xlabels, fontsize=7, rotation=rot,
                       ha="right" if rot else "center")
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    if positions:
        ax.set_xlim(min(positions) - 0.7, max(positions) + 0.7)


# ── panel drawing helpers ─────────────────────────────────────────────────────

def panel_combined_tpk(ax, tp: float, metric_key: str, col_name: str,
                       ref_line: float | None = None) -> None:
    """One bar per TPK patient; x-axis = patient ID."""
    positions = list(range(len(TPK_IDS)))
    xlabels   = list(TPK_IDS)
    vals_list, colors = [], []

    for exp_id in TPK_IDS:
        exp = EXP_BY_ID[exp_id]
        colors.append(exp["color"])
        df  = load_metric(exp, metric_key)
        grp = exp[f"{metric_key}_groups"][0]   # tumor_plus_tils_10_1 for all TPK
        if df.empty:
            vals_list.append([])
            continue
        snap = get_snap(df, tp, tol=5.0)
        vals_list.append(
            snap[snap["row_group"] == grp][col_name].dropna().tolist()
            if not snap.empty else []
        )

    draw_bars(ax, positions, xlabels, vals_list, colors, ref_line=ref_line)


def panel_single_exp(ax, exp: dict, tp: float, metric_key: str, col_name: str,
                     ref_line: float | None = None) -> None:
    """One bar per group for a single experiment; x-axis = group short label."""
    df     = load_metric(exp, metric_key)
    groups = exp[f"{metric_key}_groups"]

    if df.empty or not groups:
        ax.set_visible(False)
        return

    snap = get_snap(df, tp, tol=5.0)
    positions = list(range(len(groups)))
    xlabels   = [GROUP_STYLE.get(g, {}).get("xlabel", g) for g in groups]
    colors    = [GROUP_STYLE.get(g, {}).get("color", exp["color"]) for g in groups]
    vals_list = (
        [snap[snap["row_group"] == g][col_name].dropna().tolist() for g in groups]
        if not snap.empty else [[] for _ in groups]
    )

    draw_bars(ax, positions, xlabels, vals_list, colors, ref_line=ref_line)


# ── Figure 1 & 2: migration / infiltration ────────────────────────────────────

def fig_bars_metric(metric_key: str, col_name: str, ylabel: str,
                    timepoints: list[int], out_name: str,
                    ref_line: float | None = None) -> None:
    """
    Layout: [Combined TPK (3 patients) | MM231 | BLM]
    Rows = timepoints.
    Combined TPK column is wider (3 bars vs 2).
    """
    CL_EXPS   = [EXP_BY_ID["MM231"], EXP_BY_ID["BLM"]]
    n_rows    = len(timepoints)
    # give the combined TPK column 1.5× the width of a cell-line column
    width_ratios = [1.5, 1.0, 1.0]

    fig, axes = plt.subplots(
        n_rows, 3,
        figsize=(10, 3.2 * n_rows),
        gridspec_kw={"hspace": 0.70, "wspace": 0.45,
                     "width_ratios": width_ratios},
        squeeze=False,
    )
    fig.suptitle(
        f"{ylabel} — {'h / '.join(str(t) for t in timepoints)}h snapshots\n"
        "(bars = mean ± SEM; dots = individual wells)",
        fontsize=10, fontweight="bold", y=1.02,
    )

    # Column headers
    axes[0][0].set_title("TPK patients  (+TILs 10:1)", fontsize=9, fontweight="bold")
    for ci, exp in enumerate(CL_EXPS, start=1):
        axes[0][ci].set_title(exp["label"], fontsize=9, fontweight="bold",
                              color=exp["color"])

    for ri, tp in enumerate(timepoints):
        ax0 = axes[ri][0]
        panel_combined_tpk(ax0, tp, metric_key, col_name, ref_line=ref_line)
        ax0.set_ylabel(f"{tp} h\n{ylabel}", fontsize=8)

        for ci, exp in enumerate(CL_EXPS, start=1):
            panel_single_exp(axes[ri][ci], exp, tp, metric_key, col_name,
                             ref_line=ref_line)
            axes[ri][ci].set_ylabel("")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"{out_name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 3: cell death ──────────────────────────────────────────────────────

def fig_bars_death(timepoints: list[int], out_name: str) -> None:
    """One column per experiment (5 total); x-axis labels per group."""
    n_exp = len(EXPERIMENTS)
    n_tp  = len(timepoints)

    fig, axes = plt.subplots(
        n_tp, n_exp,
        figsize=(2.8 * n_exp, 3.2 * n_tp),
        gridspec_kw={"hspace": 0.70, "wspace": 0.45},
        squeeze=False,
    )
    fig.suptitle(
        f"Tumour Death — {'h / '.join(str(t) for t in timepoints)}h snapshots\n"
        "(SYTOX normalised to 4 h baseline; bars = mean ± SEM; dots = individual wells)",
        fontsize=10, fontweight="bold", y=1.02,
    )

    for ci, exp in enumerate(EXPERIMENTS):
        axes[0][ci].set_title(exp["label"], fontsize=9, fontweight="bold",
                              color=exp["color"])

    for ri, tp in enumerate(timepoints):
        for ci, exp in enumerate(EXPERIMENTS):
            ax     = axes[ri][ci]
            df     = load_death(exp)
            groups = exp["death_groups"]

            if df.empty:
                ax.set_visible(False)
                continue

            positions = list(range(len(groups)))
            xlabels   = [GROUP_STYLE.get(g, {}).get("xlabel", g) for g in groups]
            colors    = [GROUP_STYLE.get(g, {}).get("color", exp["color"]) for g in groups]
            vals_list = []
            for grp in groups:
                norm_df = normalise_death(df, grp)
                snap    = get_snap(norm_df, tp, tol=5.0)
                vals_list.append(snap["norm"].dropna().tolist() if not snap.empty else [])

            draw_bars(ax, positions, xlabels, vals_list, colors, ref_line=1.0)
            if ci == 0:
                ax.set_ylabel(f"{tp} h\nNorm. SYTOX", fontsize=8)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"{out_name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 4: TPK death ratio (+TILs / Tumour only) ──────────────────────────

def fig_bars_death_ratio(timepoints: list[int], out_name: str) -> None:
    """
    TPK-only combined comparison: per-well ratio of +TILs SYTOX to the
    mean only_tumor SYTOX at the same timepoint.

    ratio > 1  →  T-cell-induced excess killing above spontaneous baseline
    ratio = 1  →  identical to tumour-only
    ratio < 1  →  TILs suppressed death (unlikely; early-timepoint artefact)

    Layout: 1 row × n_timepoints panels; each panel = 3 bars (TPK077/039/072).
    """
    TPK_EXPS  = [EXP_BY_ID[i] for i in TPK_IDS]
    n_tp      = len(timepoints)
    positions = list(range(len(TPK_IDS)))
    xlabels   = list(TPK_IDS)

    fig, axes = plt.subplots(
        1, n_tp,
        figsize=(3.0 * n_tp, 3.8),
        gridspec_kw={"wspace": 0.45},
        squeeze=False,
    )
    fig.suptitle(
        "TIL-mediated killing ratio  (+TILs / Tumour only)\n"
        "(ratio > 1 = excess T-cell killing above spontaneous death baseline;\n"
        " bars = mean ± SEM; dots = individual wells)",
        fontsize=10, fontweight="bold", y=1.04,
    )

    for ci, tp in enumerate(timepoints):
        ax = axes[0][ci]
        ax.set_title(f"{tp} h", fontsize=9, fontweight="bold")

        vals_list, colors = [], []

        for exp in TPK_EXPS:
            colors.append(exp["color"])
            df = load_death(exp)
            if df.empty:
                vals_list.append([])
                continue

            # Mean only_tumor SYTOX at this timepoint (pooled across wells)
            ot_snap  = get_snap(df[df["row_group"] == "only_tumor"], tp, tol=5.0)
            if ot_snap.empty:
                vals_list.append([])
                continue
            ot_mean = ot_snap["death_sum_per_0h_area"].mean()
            if not ot_mean or np.isnan(ot_mean):
                vals_list.append([])
                continue

            # Per-well ratio for +TILs group
            til_snap = get_snap(
                df[df["row_group"] == "tumor_plus_tils_10_1"], tp, tol=5.0
            )
            if til_snap.empty:
                vals_list.append([])
                continue
            ratios = (til_snap["death_sum_per_0h_area"] / ot_mean).dropna().tolist()
            vals_list.append(ratios)

        draw_bars(ax, positions, xlabels, vals_list, colors, ref_line=1.0)
        if ci == 0:
            ax.set_ylabel("+TILs / Tumour only\n(death ratio)", fontsize=8)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"{out_name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    print("Generating migration bars (12h / 24h) ...")
    fig_bars_metric(
        metric_key="mig", col_name="density_ratio",
        ylabel="Density ratio\n(sector / outside)",
        timepoints=[12, 24],
        out_name="bars_migration",
        ref_line=1.0,
    )

    print("Generating infiltration bars (12h / 24h) ...")
    fig_bars_metric(
        metric_key="inf", col_name="inside_fraction",
        ylabel="Infiltration\n(inside_fraction)",
        timepoints=[12, 24],
        out_name="bars_infiltration",
    )

    print("Generating death bars (48 / 72 / 96 / 120h) ...")
    fig_bars_death(
        timepoints=[48, 72, 96, 120],
        out_name="bars_death",
    )

    print("Generating death ratio bars (48 / 72 / 96 / 120h) ...")
    fig_bars_death_ratio(
        timepoints=[48, 72, 96, 120],
        out_name="bars_death_ratio",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
