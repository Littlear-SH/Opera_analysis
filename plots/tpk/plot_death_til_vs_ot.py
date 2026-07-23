#!/usr/bin/env python3
"""
Per-experiment TIL 10:1 vs Only-Tumour killing curves,
normalised to 4 h and 8 h baselines.

Layout
------
Figure 1  (death_til_vs_ot_per_exp.pdf)
  2 rows (ref=4h / ref=8h)  ×  3 cols (TPK077 / TPK039 / TPK072)
  Each panel: TIL 10:1 (solid) + only_tumour (dashed) + cisplatin (dotted)
  Per-well thin lines shown behind the group mean ± SEM

Figure 2  (death_til_vs_ot_overlay.pdf)
  1 row  ×  2 cols  (ref=4h  |  ref=8h)
  All 3 patients overlaid; TIL solid, OT dashed, same colour per patient
  → shows inter-patient TIL variability directly vs matched control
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

BASE   = Path(__file__).parent.parent.parent.parent
OUTDIR = BASE / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = [
    {"id": "TPK077", "path": BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "color": "#E63946", "marker": "o",
     "exclude": {"r02c03","r02c04","r04c02","r05c02","r05c03","r06c02"}},
    {"id": "TPK039", "path": BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "color": "#457B9D", "marker": "s",
     "exclude": {"r06c07"}},
    {"id": "TPK072", "path": BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "color": "#2A9D8F", "marker": "^",
     "exclude": set()},
]

GROUPS = {
    "tumor_plus_tils_10_1": dict(label="TIL 10:1",    ls="-",  lw=2.0, alpha=1.0,  zorder=3),
    "only_tumor":           dict(label="Tumour only",  ls="--", lw=1.6, alpha=0.85, zorder=2),
    "tumor_plus_cisplatin": dict(label="+ Cisplatin",  ls=":",  lw=1.4, alpha=0.75, zorder=1),
}

METRIC    = "death_sum_per_0h_area"
VALID_HOURS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 72, 96, 120]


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
    df["experiment"] = exp["id"]
    df["hours_bin"]  = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    # Keep only the single measurement closest to each valid timepoint per position/group
    df["_dist"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_dist")
            .drop_duplicates(subset=["position", "row_group", "hours_bin"])
            .drop(columns=["_dist"]))
    return df


def get_baselines(df: pd.DataFrame, grp: str,
                  ref_hour: float, tol: float = 1.5) -> dict[str, float]:
    g = df[(df.row_group == grp) &
           (df.hours.between(ref_hour - tol, ref_hour + tol))]
    return g.groupby("position")[METRIC].mean().to_dict()


def normalise(df: pd.DataFrame, grp: str,
              baselines: dict[str, float]) -> pd.DataFrame:
    sub = df[df.row_group == grp].copy()
    sub["baseline"]   = sub["position"].map(baselines)
    sub["norm_death"] = sub[METRIC] / sub["baseline"]
    return sub


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for hb, g in df.groupby("hours_bin"):
        vals = g["norm_death"].dropna()
        recs.append({"hours_bin": hb,
                     "mean": vals.mean() if len(vals) else np.nan,
                     "sem":  float(scipy_sem(vals)) if len(vals) > 1 else 0.0,
                     "n":    len(vals)})
    return pd.DataFrame(recs).sort_values("hours_bin")


def draw_group(ax, df, grp, gstyle, exp_color, exp_marker, ref_hour):
    """Plot group mean for one group on ax."""
    baselines = get_baselines(df, grp, ref_hour)
    if not baselines:
        return
    norm = normalise(df, grp, baselines)
    smry = summarise(norm)
    if smry.empty:
        return

    # mean
    x = smry["hours_bin"].values
    y = smry["mean"].values
    e = smry["sem"].values
    mask = ~np.isnan(y)

    lbl = gstyle["label"]
    ax.plot(x[mask], y[mask],
            color=exp_color,
            ls=gstyle["ls"], lw=gstyle["lw"],
            marker=exp_marker if grp == "tumor_plus_tils_10_1" else "",
            ms=5, alpha=gstyle["alpha"],
            label=lbl, zorder=gstyle["zorder"])

    # confidence interval removed


def style_ax(ax, ref_hour, title="", show_xlabel=True):
    ax.axhline(1.0, color="#999999", lw=0.8, ls="--", zorder=0)
    ax.set_xlim(-3, 125)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=9, fontweight="bold")
    if show_xlabel:
        ax.set_xlabel("Time (h)", fontsize=8)
    ax.set_ylabel(f"Norm. SYTOX\n(rel. to {int(ref_hour)} h)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top","right"]].set_visible(False)


# ── Figure 1: per-experiment panels ──────────────────────────────────────────

def fig_per_experiment(all_dfs: dict[str, pd.DataFrame]) -> None:
    ref_hour = 4.0
    exps     = EXPERIMENTS

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.2),
        gridspec_kw={"wspace": 0.38}
    )
    fig.suptitle(
        "Tumour Death: TIL 10:1 vs Tumour Only — Per Experiment\n"
        "(SYTOX sum normalised to 4 h)",
        fontsize=10, fontweight="bold", y=1.03
    )

    for ci, exp_meta in enumerate(exps):
            ax  = axes[ci]
            df  = all_dfs[exp_meta["id"]]
            clr = exp_meta["color"]
            mkr = exp_meta["marker"]

            for grp, gstyle in GROUPS.items():
                draw_group(ax, df, grp, gstyle, clr, mkr, ref_hour)

            style_ax(ax, ref_hour,
                     title=f"{exp_meta['id']}",
                     show_xlabel=True)

            ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"death_til_vs_ot_per_exp.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── Figure 2: patients overlaid (TIL vs OT per patient, same axes) ───────────

def fig_overlay(all_dfs: dict[str, pd.DataFrame]) -> None:
    """
    Single panel, ref=4h only.
    Each patient gets its colour; TIL=solid+marker, OT=dashed, Cisplatin=dotted.
    """
    ref_hour = 4.0

    fig, ax = plt.subplots(1, 1, figsize=(7, 4.8))
    fig.suptitle(
        "TIL 10:1 vs Tumour Only — 3 Patients Overlaid\n"
        "(SYTOX sum normalised to 4 h baseline)",
        fontsize=10, fontweight="bold"
    )

    for exp_meta in EXPERIMENTS:
        df  = all_dfs[exp_meta["id"]]
        clr = exp_meta["color"]
        mkr = exp_meta["marker"]
        eid = exp_meta["id"]

        for grp, gstyle in GROUPS.items():
            baselines = get_baselines(df, grp, ref_hour)
            if not baselines:
                continue
            norm = normalise(df, grp, baselines)
            smry = summarise(norm)
            if smry.empty:
                continue

            x = smry["hours_bin"].values
            y = smry["mean"].values
            e = smry["sem"].values
            mask = ~np.isnan(y)

            lbl = eid if grp == "tumor_plus_tils_10_1" else None
            ax.plot(x[mask], y[mask],
                    color=clr,
                    ls=gstyle["ls"], lw=gstyle["lw"],
                    marker=mkr if grp == "tumor_plus_tils_10_1" else "",
                    ms=4.5, alpha=gstyle["alpha"],
                    label=lbl, zorder=gstyle["zorder"])
            # confidence interval removed

    style_ax(ax, ref_hour, title="")

    patient_handles = [
        Line2D([0],[0], color=e["color"], lw=2, marker=e["marker"],
               ms=5, label=e["id"])
        for e in EXPERIMENTS
    ]
    style_handles = [
        Line2D([0],[0], color="grey", lw=2.0, ls="-",  label="TIL 10:1"),
        Line2D([0],[0], color="grey", lw=1.6, ls="--", label="Tumour only"),
        Line2D([0],[0], color="grey", lw=1.4, ls=":",  label="+ Cisplatin"),
    ]
    leg1 = ax.legend(handles=patient_handles,
                     fontsize=7.5, frameon=False,
                     loc="upper left", title="Patient", title_fontsize=7.5)
    ax.add_artist(leg1)
    ax.legend(handles=style_handles,
              fontsize=7.5, frameon=False,
              loc="lower right", title="Condition", title_fontsize=7.5)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"death_til_vs_ot_overlay.{ext}"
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
    main()
