#!/usr/bin/env python3
"""
MM231 and BLM cell line comparison plots.
Mirrors the TPK comparison pipeline but adapted for:
  - 0–48h timespan
  - Groups: only_tumor / tumor_plus_mock_t_cell / tumor_plus_{ropn1,gp100}_t_cell
  - Single T cell condition per experiment (no dose response)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem
from matplotlib.lines import Line2D

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # plots/ for plot_config
import plot_config as pc

COHORT = "cell_line"

# Populated from plot_config.json — see configure()
EXPERIMENTS: list = []
OUTDIR: Path = Path(".")
VALID_HOURS: list = []
MAX_HOURS = 50.0
SNAP_TOL  = 2.5


def configure(config_path=None) -> None:
    """Load experiment definitions and timepoint grid from the JSON config."""
    global EXPERIMENTS, OUTDIR, VALID_HOURS, MAX_HOURS, SNAP_TOL
    pc.set_config_path(config_path)
    EXPERIMENTS = pc.load_cohort(COHORT)
    # Scripts here refer to til_group / mock_group directly
    for exp in EXPERIMENTS:
        exp["til_group"]  = pc.group_of(exp, "til")
        exp["mock_group"] = pc.group_of(exp, "mock")
    OUTDIR = pc.get_outdir(COHORT)
    tp = pc.get_timepoints(COHORT)
    VALID_HOURS = tp["valid_hours"]
    MAX_HOURS   = tp["max_hours"]
    SNAP_TOL    = tp.get("snap_tolerance", 2.5)


def snap_hour(h):
    """Snap to the nearest configured grid point, within SNAP_TOL hours."""
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    return float(nearest) if abs(nearest - h) <= SNAP_TOL else float("nan")


def load_metric(exp, csv, group, metric):
    p = exp["path"] / csv
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["row_group"] == group].copy()
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    df["_d"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_d")
            .drop_duplicates(subset=["position", "hours_bin"])
            .drop(columns=["_d"], errors="ignore"))
    g = df.groupby("hours_bin")[metric]
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem().fillna(0)})


def norm_to_4h(_, exp, csv, group, metric):
    """Load data and normalise each well to its 4h value."""
    p = exp["path"] / csv
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["row_group"] == group].copy()
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    t4 = df[df["hours_bin"] == 4].groupby("position")[metric].mean()
    df["_norm"] = df.apply(lambda r: r[metric] / t4.get(r["position"], np.nan), axis=1)
    df = df.dropna(subset=["_norm"])
    g = df.groupby("hours_bin")["_norm"]
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem().fillna(0)})


def plot_timecourse(ax, data, color, marker, label, lw=1.8, alpha=1.0, ls="-"):
    if data.empty:
        return
    x, y, e = data.index.values.astype(float), data["mean"].values, data["sem"].values
    mask = ~np.isnan(y)
    ax.plot(x[mask], y[mask], color=color, marker=marker, lw=lw, ms=5,
            label=label, alpha=alpha, ls=ls)
    ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask], color=color, alpha=0.12)


def style_ax(ax, ylabel, xlim=(0, 50)):
    ax.set_xlabel("Time (h)", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_xlim(*xlim)
    ax.tick_params(labelsize=7)
    ax.spines[["top","right"]].set_visible(False)


# ── Figure 1: Death + Infiltration + CI per experiment ───────────────────────

def _load_infiltration_fraction(exp, group):
    """Inside fraction: tcell_residence_metrics (BLM) or tcell_tumor_metrics (MM231)."""
    p_res = exp["path"] / "tcell_residence_metrics.csv"
    if p_res.exists():
        return load_metric(exp, "tcell_residence_metrics.csv", group, "inside_fraction")
    p_tm = exp["path"] / "tcell_tumor_metrics.csv"
    if not p_tm.exists():
        return pd.DataFrame()
    df = pd.read_csv(p_tm)
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["row_group"] == group].copy()
    df = df[df["hours"] <= MAX_HOURS]
    df["inside_fraction"] = df["tcell_components_inside"] / df["tcell_component_count"].replace(0, np.nan)
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin", "inside_fraction"])
    df["_d"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_d")
            .drop_duplicates(subset=["position", "hours_bin"])
            .drop(columns=["_d"], errors="ignore"))
    g = df.groupby("hours_bin")["inside_fraction"]
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem().fillna(0)})


def _load_infiltration_count(exp, group):
    """Absolute T cell count inside tumor: normalised column name across experiments."""
    p_res = exp["path"] / "tcell_residence_metrics.csv"
    if p_res.exists():
        df = pd.read_csv(p_res)
        # BLM: column is "inside_components"
        col = "inside_components" if "inside_components" in df.columns else None
    else:
        p_tm = exp["path"] / "tcell_tumor_metrics.csv"
        if not p_tm.exists():
            return pd.DataFrame()
        df = pd.read_csv(p_tm)
        # MM231: column is "tcell_components_inside"
        col = "tcell_components_inside" if "tcell_components_inside" in df.columns else None

    if col is None:
        return pd.DataFrame()
    if exp["exclude"]:
        df = df[~df["position"].isin(exp["exclude"])]
    df = df[df["row_group"] == group].copy()
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    df["_d"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_d")
            .drop_duplicates(subset=["position", "hours_bin"])
            .drop(columns=["_d"], errors="ignore"))
    g = df.groupby("hours_bin")[col]
    return pd.DataFrame({"mean": g.mean(), "sem": g.sem().fillna(0)})


# Panel definitions: (key, ylabel, xlim, loader_fn)
PANELS = [
    ("death",    "SYTOX Intensity\nnorm. to 4h",     (4, 50),  None),
    ("fraction", "Infiltration\nInside Fraction",     (0, 50),  None),
    ("count",    "Infiltration\nT cells inside (count)", (0, 50), None),
]


def _draw_panel(ax, exp, panel_key, title=True, legend_fs=6):
    """Draw one panel type onto ax for the given experiment."""
    c, m = exp["color"], exp["marker"]
    conditions = [
        (exp["til_group"],  dict(lw=2.0, alpha=1.0, ls="-",  label="TCR T cells")),
        (exp["mock_group"], dict(lw=1.0, alpha=0.5, ls=":",  label="Mock T cells")),
    ]
    if panel_key == "death":
        for grp, style in conditions:
            d = norm_to_4h(None, exp, "tumor_death_metrics.csv", grp, "sytox_mean_inside")
            plot_timecourse(ax, d, c, m if grp == exp["til_group"] else "", **style)
        if title:
            ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        style_ax(ax, "SYTOX Intensity\nnorm. to 4h", xlim=(4, 50))
    elif panel_key == "fraction":
        for grp, style in conditions:
            d = _load_infiltration_fraction(exp, grp)
            plot_timecourse(ax, d, c, m if grp == exp["til_group"] else "", **style)
        if title:
            ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        style_ax(ax, "Infiltration\nInside Fraction")
    elif panel_key == "count":
        for grp, style in conditions:
            d = _load_infiltration_count(exp, grp)
            plot_timecourse(ax, d, c, m if grp == exp["til_group"] else "", **style)
        if title:
            ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        style_ax(ax, "Infiltration\nT cells inside (count)")
    ax.legend(fontsize=legend_fs, frameon=False)



def fig_per_experiment():
    # ── Combined 3×2 figure ───────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 2, figsize=(10, 10),
                             gridspec_kw={"hspace": 0.48, "wspace": 0.38})
    fig.suptitle("MM231 & BLM — T Cell Activity", fontsize=11, fontweight="bold")

    for col, exp in enumerate(EXPERIMENTS):
        for row, key in enumerate(("death", "fraction", "count")):
            _draw_panel(axes[row, col], exp, key)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"cellline_per_experiment.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)

    # Individual per-metric files, figsize=(6, 4)
    for key, fname_base in [("death",    "cellline_death"),
                             ("fraction", "cellline_infiltration_fraction"),
                             ("count",    "cellline_infiltration_count")]:
        for exp in EXPERIMENTS:
            fig_s, ax_s = plt.subplots(figsize=(6, 4))
            _draw_panel(ax_s, exp, key, title=True, legend_fs=8)
            fig_s.tight_layout()
            for ext in ("pdf", "png"):
                p = OUTDIR / f"{fname_base}_{exp['id']}.{ext}"
                fig_s.savefig(p, dpi=150, bbox_inches="tight")
                print(f"Saved {p}")
            plt.close(fig_s)


# ── Migration Index helper ────────────────────────────────────────────────────

# Condition display config: solid line for TCR-T, dashed for mock
COND_STYLE = {
    "tcr":  dict(ls="-",  lw=2.0, alpha=1.0),
    "mock": dict(ls="--", lw=1.4, alpha=0.75),
}
# Condition display names; overridable per experiment via the "conditions"
# block in plot_config.json
COND_LABEL_DEFAULT = {"tcr": "TCR T cells", "mock": "Mock T cells"}


def cond_label(exp, cond):
    for c in exp.get("conditions", []):
        if c.get("key") == cond and c.get("label"):
            return c["label"]
    return COND_LABEL_DEFAULT.get(cond, cond)


def _draw_migration_panel(ax, exp, title=True, legend_fs=8):
    """Draw Migration Index (mock vs TCR-T) for one experiment onto ax."""
    p = exp["path"] / "migration_enhanced_cellline.csv"
    if not p.exists():
        ax.set_title(exp["label"] if title else "", fontsize=9, fontweight="bold")
        return
    df = pd.read_csv(p)
    df = df[df["hours"] <= MAX_HOURS]
    df["hours_bin"] = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin", "chemotaxis_index", "condition"])
    for cond in ("mock", "tcr"):
        sub = df[df["condition"] == cond]
        if sub.empty:
            continue
        g = sub.groupby("hours_bin")["chemotaxis_index"]
        smry = pd.DataFrame({"mean": g.mean(), "sem": g.sem().fillna(0)})
        label = cond_label(exp, cond)
        style = COND_STYLE[cond]
        plot_timecourse(ax, smry, exp["color"],
                        exp["marker"] if cond == "tcr" else "",
                        label=label, **style)
    ax.axhline(0, color="#999", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(-2, MAX_HOURS + 2)
    ax.set_ylim(-0.55, 0.55)
    ax.set_xlabel("Time (h)", fontsize=9)
    ax.set_ylabel("Migration Index", fontsize=9)
    if title:
        ax.set_title(exp["label"], fontsize=9, fontweight="bold")
    ax.legend(fontsize=legend_fs, frameon=False)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def fig_migration_index():
    """
    Combined 1×2 overview + individual square figures per cell line.
    Each cell line individual figure: 2×2 grid
      death | infiltration fraction
      infiltration count | migration index
    """
    # ── Combined 1×2 ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5),
                             gridspec_kw={"wspace": 0.35})
    fig.suptitle("Migration Index — Mock vs TCR-T cells",
                 fontsize=10, fontweight="bold")
    for ax, exp in zip(axes, EXPERIMENTS):
        _draw_migration_panel(ax, exp)
    for ext in ("pdf", "png"):
        p = OUTDIR / f"cellline_migration_index.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)

    # Individual migration index per cell line, figsize=(6, 4)
    for exp in EXPERIMENTS:
        fig_m, ax_m = plt.subplots(figsize=(6, 4))
        _draw_migration_panel(ax_m, exp, title=True, legend_fs=8)
        fig_m.tight_layout()
        for ext in ("pdf", "png"):
            p = OUTDIR / f"cellline_migration_index_{exp['id']}.{ext}"
            fig_m.savefig(p, dpi=150, bbox_inches="tight")
            print(f"Saved {p}")
        plt.close(fig_m)

    # ── Individual per-cell-line: 2×2 square (all 4 metrics) ─────────────────
    for exp in EXPERIMENTS:
        fig_s, axes_s = plt.subplots(2, 2, figsize=(8, 8),
                                     gridspec_kw={"hspace": 0.42, "wspace": 0.38})
        fig_s.suptitle(exp["label"], fontsize=11, fontweight="bold")
        _draw_panel(axes_s[0, 0], exp, "death",    title=False, legend_fs=7)
        _draw_panel(axes_s[0, 1], exp, "fraction", title=False, legend_fs=7)
        _draw_panel(axes_s[1, 0], exp, "count",    title=False, legend_fs=7)
        _draw_migration_panel(axes_s[1, 1], exp,   title=False, legend_fs=7)
        axes_s[0, 0].set_title("Tumour death",          fontsize=8, fontweight="bold")
        axes_s[0, 1].set_title("Infiltration fraction",  fontsize=8, fontweight="bold")
        axes_s[1, 0].set_title("T cells inside (count)", fontsize=8, fontweight="bold")
        axes_s[1, 1].set_title("Migration Index",        fontsize=8, fontweight="bold")
        for ext in ("pdf", "png"):
            p = OUTDIR / f"cellline_{exp['id']}.{ext}"
            fig_s.savefig(p, dpi=150, bbox_inches="tight")
            print(f"Saved {p}")
        plt.close(fig_s)

    # ── Individual per-cell-line: 4×1 portrait rectangle (4:6 ratio) ──────────
    for exp in EXPERIMENTS:
        fig_r, axes_r = plt.subplots(4, 1, figsize=(4, 6),
                                     gridspec_kw={"hspace": 0.50})
        fig_r.suptitle(exp["label"], fontsize=12, fontweight="bold", y=1.01)
        _draw_panel(axes_r[0], exp, "death",    title=False, legend_fs=8)
        _draw_panel(axes_r[1], exp, "fraction", title=False, legend_fs=8)
        _draw_panel(axes_r[2], exp, "count",    title=False, legend_fs=8)
        _draw_migration_panel(axes_r[3], exp,   title=False, legend_fs=8)
        axes_r[0].set_title("Tumour death",          fontsize=9, fontweight="bold")
        axes_r[1].set_title("Infiltration fraction",  fontsize=9, fontweight="bold")
        axes_r[2].set_title("T cells inside (count)", fontsize=9, fontweight="bold")
        axes_r[3].set_title("Migration Index",        fontsize=9, fontweight="bold")
        for ext in ("pdf", "png"):
            p = OUTDIR / f"cellline_{exp['id']}_rect.{ext}"
            fig_r.savefig(p, dpi=150, bbox_inches="tight")
            print(f"Saved {p}")
        plt.close(fig_r)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    pc.add_config_arg(ap)
    ap.add_argument("--output-dir", default=None,
                    help="Override the figure output directory")
    args = ap.parse_args()

    configure(args.plot_config)

    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)

    fig_per_experiment()
    fig_migration_index()
    print("Done.")
