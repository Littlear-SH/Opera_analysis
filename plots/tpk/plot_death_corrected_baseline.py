#!/usr/bin/env python3
"""
Tumour-death analysis with corrected baselines (4 h and 8 h).

Background: the 0 h SYTOX measurement in TIL-containing wells is inflated
by dead T-cells in the inoculum.  Normalising to 4 h (dead T-cell debris
largely cleared) or 8 h (full clearance) gives a cleaner killing baseline.

Outputs
-------
Figure/death_corrected_4h_baseline.pdf/.png   — 3 experiments × 3 groups
Figure/death_corrected_8h_baseline.pdf/.png
Figure/death_corrected_combined.pdf/.png      — 2×3 panel (4h | 8h side by side)
analysis_output/tumor_death_corrected.csv     — per-experiment corrected table
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

BASE = Path(__file__).parent.parent.parent.parent

EXPERIMENTS = [
    {"id": "TPK077", "path": BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "color": "#E63946", "marker": "o",
     "exclude": ["r02c03","r02c04","r04c02","r05c02","r05c03","r06c02"]},
    {"id": "TPK039", "path": BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "color": "#457B9D", "marker": "s",
     "exclude": ["r06c07"]},
    {"id": "TPK072", "path": BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "color": "#2A9D8F", "marker": "^",
     "exclude": []},
]

GROUPS = {
    "tumor_plus_tils_10_1": dict(label="TIL 10:1", ls="-",  lw=2.0, alpha=1.0),
    "only_tumor":           dict(label="Tumour only", ls="--", lw=1.4, alpha=0.8),
    "tumor_plus_cisplatin": dict(label="+ Cisplatin",  ls=":",  lw=1.4, alpha=0.8),
}

METRIC      = "death_sum_per_0h_area"   # total SYTOX / fixed 0h area
VALID_HOURS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 72, 96, 120]
OUTDIR      = BASE / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def snap_hour(h: float):
    """0h uses strict ±1h so ~2h timepoints (e.g. BLM 1.97h) are skipped."""
    nearest = min(VALID_HOURS, key=lambda v: abs(v - h))
    dist = abs(nearest - h)
    if nearest == 0:
        tol = 1.0
    elif nearest <= 48:
        tol = 2.0
    else:
        tol = 5.0
    return float(nearest) if dist <= tol else float('nan')


def load_exp(exp: dict) -> pd.DataFrame:
    p = exp["path"] / "tumor_death_metrics.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    excl = set(exp.get("exclude", []))
    if excl:
        df = df[~df["position"].isin(excl)]
    df["experiment"] = exp["id"]
    df["hours_bin"]  = df["hours"].apply(snap_hour)
    df = df.dropna(subset=["hours_bin"])
    # Keep only the single measurement closest to each valid timepoint per position/group
    df["_dist"] = (df["hours"] - df["hours_bin"]).abs()
    df = (df.sort_values("_dist")
            .drop_duplicates(subset=["position", "row_group", "hours_bin"])
            .drop(columns=["_dist"]))
    return df


def get_baseline(df: pd.DataFrame, grp: str, ref_hour: float,
                 tol: float = 1.5) -> dict[str, float]:
    """Return {position: baseline_value} at ref_hour ± tol."""
    g = df[(df.row_group == grp) &
           (df.hours >= ref_hour - tol) &
           (df.hours <= ref_hour + tol)]
    return g.groupby("position")[METRIC].mean().to_dict()


def normalise(df: pd.DataFrame, grp: str,
              baselines: dict[str, float]) -> pd.DataFrame:
    sub = df[df.row_group == grp].copy()
    sub["baseline"] = sub["position"].map(baselines)
    sub["norm_death"] = sub[METRIC] / sub["baseline"]
    return sub


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for hb, g in df.groupby("hours_bin"):
        vals = g["norm_death"].dropna()
        recs.append({
            "hours_bin": hb,
            "mean": vals.mean() if len(vals) else np.nan,
            "sem":  float(scipy_sem(vals)) if len(vals) > 1 else 0.0,
            "n":    len(vals),
        })
    return pd.DataFrame(recs).sort_values("hours_bin")


# ── main plotting function ─────────────────────────────────────────────────────

def make_figure(all_dfs: list[pd.DataFrame],
                ref_hour: float,
                axes_col: list) -> None:
    """Fill one column of axes (one row per experiment)."""

    for ax, exp_meta in zip(axes_col, EXPERIMENTS):
        exp_df = next((d for d in all_dfs if (d["experiment"] == exp_meta["id"]).any()), None)
        if exp_df is None or exp_df.empty:
            continue

        ref_label = f"{int(ref_hour)} h baseline"
        ax.set_title(f"{exp_meta['id']}  (ref = {int(ref_hour)} h)",
                     fontsize=8, fontweight="bold")

        for grp, gstyle in GROUPS.items():
            baselines = get_baseline(exp_df, grp, ref_hour)
            if not baselines:
                continue
            norm = normalise(exp_df, grp, baselines)
            smry = summarise(norm)
            if smry.empty or smry["mean"].isna().all():
                continue

            x = smry["hours_bin"].values
            y = smry["mean"].values
            e = smry["sem"].values
            mask = ~np.isnan(y)

            ax.plot(x[mask], y[mask],
                    color=exp_meta["color"],
                    ls=gstyle["ls"], lw=gstyle["lw"],
                    marker=exp_meta["marker"] if grp == "tumor_plus_tils_10_1" else "",
                    ms=5, alpha=gstyle["alpha"],
                    label=gstyle["label"])
            if grp == "tumor_plus_tils_10_1":
                ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                                color=exp_meta["color"], alpha=0.12)

        ax.axhline(1.0, color="grey", lw=0.7, ls="--", zorder=0)
        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel(f"Norm. SYTOX\n(rel. to {int(ref_hour)} h)", fontsize=8)
        ax.set_xlim(-2, 125)
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=7)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")


# ── combined figure ───────────────────────────────────────────────────────────

def make_combined(all_dfs: list[pd.DataFrame]) -> None:
    n_exp = len(EXPERIMENTS)
    fig, axes = plt.subplots(n_exp, 2, figsize=(11, 3.8 * n_exp),
                             gridspec_kw={"hspace": 0.50, "wspace": 0.38})
    fig.suptitle("Tumour Death Kinetics — Corrected Baseline\n"
                 "(SYTOX sum normalised to 4 h or 8 h to remove dead-T-cell artefact)",
                 fontsize=10, fontweight="bold", y=1.01)

    make_figure(all_dfs, ref_hour=4.0,  axes_col=[axes[i][0] for i in range(n_exp)])
    make_figure(all_dfs, ref_hour=8.0,  axes_col=[axes[i][1] for i in range(n_exp)])

    # Column headers
    axes[0][0].set_title(f"TPK077  (ref = 4 h)", fontsize=8, fontweight="bold",
                         color="#E63946")
    # done via make_figure already; add a super-header for each column
    for ci, ref in enumerate([4, 8]):
        axes[0][ci].annotate(f"Baseline = {ref} h",
                             xy=(0.5, 1.18), xycoords="axes fraction",
                             ha="center", fontsize=9, fontweight="bold",
                             color="black")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"death_corrected_combined.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── pooled cross-experiment summary figure ────────────────────────────────────

def make_pooled(all_dfs: list[pd.DataFrame]) -> None:
    """
    One row per baseline (4h / 8h), one column per group.
    Lines = experiments (colour-coded). Shows inter-patient variability.
    """
    combined = pd.concat(all_dfs, ignore_index=True)
    groups_to_show = ["tumor_plus_tils_10_1", "only_tumor", "tumor_plus_cisplatin"]
    group_labels   = ["TIL 10:1", "Tumour only", "+ Cisplatin"]
    ref_hours      = [4.0, 8.0]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7),
                             gridspec_kw={"hspace": 0.50, "wspace": 0.38})
    fig.suptitle("Pooled Killing Kinetics — 3 Patients, Two Baselines",
                 fontsize=10, fontweight="bold")

    for ri, ref_hour in enumerate(ref_hours):
        for ci, (grp, glabel) in enumerate(zip(groups_to_show, group_labels)):
            ax = axes[ri][ci]
            ax.set_title(glabel, fontsize=8, fontweight="bold")

            for exp_meta in EXPERIMENTS:
                exp_df = combined[combined["experiment"] == exp_meta["id"]]
                if exp_df.empty:
                    continue
                baselines = get_baseline(exp_df, grp, ref_hour)
                if not baselines:
                    continue
                norm = normalise(exp_df, grp, baselines)
                smry = summarise(norm)
                if smry.empty:
                    continue

                x = smry["hours_bin"].values
                y = smry["mean"].values
                e = smry["sem"].values
                mask = ~np.isnan(y)

                ax.plot(x[mask], y[mask],
                        color=exp_meta["color"], marker=exp_meta["marker"],
                        lw=1.8, ms=5, label=exp_meta["id"])
                ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                                color=exp_meta["color"], alpha=0.12)

            ax.axhline(1.0, color="grey", lw=0.7, ls="--", zorder=0)
            ax.set_xlabel("Time (h)", fontsize=8)
            ax.set_ylabel(f"Norm. SYTOX (ref {int(ref_hour)} h)", fontsize=8)
            ax.set_xlim(-2, 125)
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=7)
            ax.spines[["top","right"]].set_visible(False)
            if ci == 0:
                ax.set_ylabel(f"Ref = {int(ref_hour)} h\n\nNorm. SYTOX", fontsize=8)
            ax.legend(fontsize=6.5, frameon=False)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"death_corrected_pooled.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


# ── save corrected CSV ────────────────────────────────────────────────────────

def save_csv(all_dfs: list[pd.DataFrame]) -> None:
    records = []
    combined = pd.concat(all_dfs, ignore_index=True)

    for exp_meta in EXPERIMENTS:
        exp_df = combined[combined["experiment"] == exp_meta["id"]]
        if exp_df.empty:
            continue
        for grp in GROUPS:
            for ref_hour, ref_label in [(4.0, "ref4h"), (8.0, "ref8h")]:
                baselines = get_baseline(exp_df, grp, ref_hour)
                if not baselines:
                    continue
                norm = normalise(exp_df, grp, baselines)
                norm["ref_hour"]  = ref_hour
                norm["ref_label"] = ref_label
                records.append(norm[["experiment","hours","hours_bin","position",
                                     "row_group","ref_hour","norm_death",
                                     METRIC,"tumor_area_fraction"]])

    out = pd.concat(records, ignore_index=True)
    csv_path = OUTDIR / "death_corrected_summary.csv"
    out.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    all_dfs = []
    for exp in EXPERIMENTS:
        df = load_exp(exp)
        if df.empty:
            print(f"[WARN] No data for {exp['id']}")
            continue
        all_dfs.append(df)
        print(f"Loaded {exp['id']}: {len(df)} rows, "
              f"{df['position'].nunique()} wells, "
              f"groups: {sorted(df['row_group'].unique())}")

    if not all_dfs:
        print("No data.")
        return

    make_combined(all_dfs)
    make_pooled(all_dfs)
    save_csv(all_dfs)
    print("\nDone.")


if __name__ == "__main__":
    main()
