#!/usr/bin/env python3
"""
Enhanced migration analysis for TIL co-culture (10:1 only).

New metrics added on top of the existing V3 density_ratio:

  migration_fraction      between_count / total_count
                          Normalised directional bias (0–1). Robust to
                          overall T-cell death because denominator tracks
                          the surviving pool.

  chemotaxis_index (CI)   (D_between - D_outside) / (D_between + D_outside)
                          Bounded [-1, +1]. +1 = all cells facing tumor,
                          0 = random, -1 = all cells facing away.
                          Analogous to Boyden-chamber chemotaxis index.

  net_accum_rate          Δ(between_count) / Δt  [cells / hour]
                          Rate of T-cell accumulation in directional zone.
                          Positive = cells moving toward tumor.

  infiltration_efficiency inside_count / between_count
                          Fraction of directional-zone T-cells that actually
                          crossed into the tumour. Links migration to killing.

  cum_migration_fraction  Running AUC (trapezoidal) of migration_fraction.
                          Captures integrated directional effort over time.

Outputs:
  analysis_output/migration_enhanced_10_1.csv    — per-well, per-timepoint
  analysis_output/migration_summary_10_1.csv     — mean ± SEM binned to ~4h
  Figure/migration_enhanced_10_1.pdf/.png        — 3×2 figure
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent.parent

CELL_LINE_BASE = BASE.parent / "cell line"

EXPERIMENTS = [
    {
        "id":    "TPK077",
        "path":  BASE / "260116 TPK077 co-culture SH" / "analysis_output",
        "exclude": ["r02c03", "r02c04", "r03c04", "r04c02", "r05c02", "r05c03", "r06c02"],
        "color": "#E63946",
        "marker": "o",
    },
    {
        "id":    "TPK039",
        "path":  BASE / "260123 TPK039 co-culture SH" / "analysis_output",
        "exclude": ["r06c07"],
        "color": "#457B9D",
        "marker": "s",
    },
    {
        "id":    "TPK072",
        "path":  BASE / "260130 TPK072 co-culture SH" / "analysis_output",
        "exclude": [],
        "color": "#2A9D8F",
        "marker": "^",
    },
]

CELL_LINE_EXPERIMENTS = [
    # MM231: mock vs TCR-T (ROPN1), analysed separately then compared
    {
        "id":        "MM231",
        "condition": "mock",
        "label":     "MM231 Mock",
        "path":      CELL_LINE_BASE / "250917 MM231 co-culture SH" / "analysis_output",
        "group":     "tumor_plus_mock_t_cell",
        "exclude":   [],
        "color":     "#E76F51",
        "marker":    "D",
    },
    {
        "id":        "MM231",
        "condition": "tcr",
        "label":     "MM231 ROPN1 TCR-T",
        "path":      CELL_LINE_BASE / "250917 MM231 co-culture SH" / "analysis_output",
        "group":     "tumor_plus_ropn1_t_cell",
        "exclude":   [],
        "color":     "#E76F51",
        "marker":    "D",
    },
    # BLM: mock vs TCR-T (gp100), analysed separately then compared
    {
        "id":        "BLM",
        "condition": "mock",
        "label":     "BLM Mock",
        "path":      CELL_LINE_BASE / "251114 BLM co-culture PB SH" / "analysis_output_full_1788",
        "group":     "tumor_plus_mock_t_cell",
        "exclude":   [],
        "color":     "#8338EC",
        "marker":    "P",
    },
    {
        "id":        "BLM",
        "condition": "tcr",
        "label":     "BLM gp100 TCR-T",
        "path":      CELL_LINE_BASE / "251114 BLM co-culture PB SH" / "analysis_output_full_1788",
        "group":     "tumor_plus_gp100_t_cell",
        "exclude":   [],
        "color":     "#8338EC",
        "marker":    "P",
    },
]

GROUP_10_1 = "tumor_plus_tils_10_1"
BIN_EDGES  = [0, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 60, 84, 110, 130]

# ── Utilities ─────────────────────────────────────────────────────────────────

def bin_hour(h: float, edges: list[float]) -> float:
    """Assign h to the nearest bin centre."""
    centres = [(edges[i] + edges[i+1]) / 2 for i in range(len(edges)-1)]
    return min(centres, key=lambda c: abs(c - h))


def load_exp(exp: dict) -> dict[str, pd.DataFrame]:
    """Load migration, residence, and death CSVs for one experiment."""
    path = exp["path"]
    excl = set(exp.get("exclude", []))

    def _read(fname: str) -> pd.DataFrame:
        p = path / fname
        if not p.exists():
            return pd.DataFrame()
        df = pd.read_csv(p)
        if excl:
            df = df[~df["position"].isin(excl)]
        return df

    return {
        "mig":   _read("tcell_migration_metrics_v3.csv"),
        "res":   _read("tcell_residence_metrics.csv"),
        "death": _read("tumor_death_metrics.csv"),
    }


# ── Core: compute enhanced metrics ────────────────────────────────────────────

def compute_enhanced(exp: dict) -> pd.DataFrame:
    """
    Merge migration + residence for 10:1 wells, compute new metrics,
    and add cumulative AUC per position.
    """
    data = load_exp(exp)
    mig  = data["mig"]
    res  = data["res"]

    if mig.empty:
        return pd.DataFrame()

    grp = exp.get("group", GROUP_10_1)
    mig  = mig[mig["row_group"] == grp].copy()

    if not res.empty:
        # Normalise column names across different pipeline versions
        res = res.rename(columns={
            "total_components": "total_count",
            "inside_components": "inside_count",
        })
        cols = ["time_index", "position"]
        for c in ["total_count", "inside_count", "inside_fraction"]:
            if c in res.columns:
                cols.append(c)
        res = res[res["row_group"] == grp][cols].copy()
    else:
        res = pd.DataFrame()

    if not res.empty:
        df = mig.merge(res, on=["time_index", "position"], how="left")
    else:
        df = mig.copy()
        df["total_count"] = np.nan
        df["inside_count"] = np.nan
        df["inside_fraction"] = np.nan

    # ── New metrics ──────────────────────────────────────────────────────────

    # 1. migration_fraction: normalised by total T-cell count
    df["migration_fraction"] = np.where(
        df["total_count"] > 0,
        df["between_count"] / df["total_count"],
        np.nan,
    )

    # 2. chemotaxis_index: bounded [-1, +1]
    denom = df["between_density"] + df["outside_density"]
    df["chemotaxis_index"] = np.where(
        denom > 0,
        (df["between_density"] - df["outside_density"]) / denom,
        np.nan,
    )

    # 3. net_accum_rate: Δ(between_count)/Δt per position (cells/h)
    df = df.sort_values(["position", "hours"])
    df["net_accum_rate"] = (
        df.groupby("position")["between_count"]
          .diff()
        / df.groupby("position")["hours"].diff()
    )

    # 4. infiltration_efficiency: inside_count / between_count
    df["infiltration_efficiency"] = np.where(
        df["between_count"] > 0,
        df["inside_count"] / df["between_count"],
        np.nan,
    )

    # 5. cum_migration_fraction: per-position trapezoidal AUC
    cum_list = []
    for pos, grp in df.groupby("position"):
        grp = grp.sort_values("hours")
        valid = grp[["hours", "migration_fraction"]].dropna()
        cum = np.zeros(len(grp))
        if len(valid) > 1:
            _ = np.trapezoid(valid["migration_fraction"].values,
                             valid["hours"].values)  # total AUC (unused; running below)
            # running cumulative (recompute per row)
            running = [0.0]
            for i in range(1, len(valid)):
                running.append(np.trapezoid(
                    valid["migration_fraction"].values[:i+1],
                    valid["hours"].values[:i+1]
                ))
            # map back to full index
            idx_map = dict(zip(valid.index, running))
            cum = [idx_map.get(i, np.nan) for i in grp.index]
        df.loc[grp.index, "cum_migration_fraction"] = cum

    df["experiment"] = exp["id"]
    df["hours_bin"]  = df["hours"].apply(lambda h: bin_hour(h, BIN_EDGES))

    return df


# ── Summary: mean ± SEM per experiment × time bin ─────────────────────────────

METRICS_ENHANCED = [
    "density_ratio",
    "migration_fraction",
    "chemotaxis_index",
    "net_accum_rate",
    "infiltration_efficiency",
    "cum_migration_fraction",
    "inside_fraction",
]


def make_summary(df: pd.DataFrame, by: list[str] = ["experiment","hours_bin"]) -> pd.DataFrame:
    records = []
    for keys, grp in df.groupby(by):
        key_dict = dict(zip(by, keys)) if isinstance(keys, tuple) else {by[0]: keys}
        rec = {**key_dict}
        for m in METRICS_ENHANCED:
            if m not in grp.columns:
                continue
            vals = grp[m].dropna()
            rec[f"{m}_mean"] = vals.mean() if len(vals) else np.nan
            rec[f"{m}_sem"]  = float(scipy_sem(vals)) if len(vals) > 1 else 0.0
            rec[f"{m}_n"]    = len(vals)
        records.append(rec)
    return pd.DataFrame(records)


# ── Plotting ──────────────────────────────────────────────────────────────────

PANEL_SPECS = [
    # (metric_stem, y-label, row, col)
    ("density_ratio",          "Density Ratio\n(between / outside)",   0, 0),
    ("migration_fraction",     "Migration Fraction\n(between / total)", 0, 1),
    ("chemotaxis_index",       "Migration Index\n(−1 to +1)",            1, 0),
    ("net_accum_rate",         "Net Accum. Rate\n(cells h⁻¹)",          1, 1),
    ("infiltration_efficiency","Infiltration Efficiency\n(inside / between)", 2, 0),
    ("cum_migration_fraction", "Cumulative Migration\n(AUC, fraction·h)",    2, 1),
]


def plot_enhanced(all_dfs: list[pd.DataFrame], outdir: Path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10),
                             gridspec_kw={"hspace": 0.50, "wspace": 0.38})
    fig.suptitle("T-cell Migration — Enhanced Analysis  (TIL 10:1 vs Tumour)",
                 fontsize=11, fontweight="bold", y=0.98)

    combined = pd.concat(all_dfs, ignore_index=True)

    for stem, ylabel, ri, ci in PANEL_SPECS:
        ax = axes[ri][ci]
        mean_col = f"{stem}_mean"
        sem_col  = f"{stem}_sem"

        # Per-experiment lines
        for exp, sub in combined.groupby("experiment"):
            exp_meta = next(e for e in EXPERIMENTS if e["id"] == exp)
            smry = make_summary(sub, ["hours_bin"])
            smry = smry.sort_values("hours_bin")
            if mean_col not in smry.columns:
                continue
            x = smry["hours_bin"].values
            y = smry[mean_col].values
            e = smry[sem_col].values

            mask = ~np.isnan(y)
            ax.plot(x[mask], y[mask],
                    color=exp_meta["color"],
                    marker=exp_meta["marker"],
                    lw=1.8, ms=5, label=exp)
            ax.fill_between(x[mask],
                            (y-e)[mask], (y+e)[mask],
                            color=exp_meta["color"], alpha=0.12)

        # Reference line at y=1 for ratio metrics
        if stem in ("density_ratio",):
            ax.axhline(1.0, color="grey", lw=0.8, ls="--", zorder=0)
        if stem == "chemotaxis_index":
            ax.axhline(0.0, color="grey", lw=0.8, ls="--", zorder=0)

        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xlim(-2, 125)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper right")

    # Annotate what's new
    for ri, ci in [(0,1),(1,0),(1,1),(2,0),(2,1)]:
        axes[ri][ci].set_facecolor("#FAFFF9")

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = outdir / f"migration_enhanced_10_1.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


def plot_correlation_panel(all_dfs: list[pd.DataFrame], outdir: Path):
    """
    Scatter: chemotaxis_index vs inside_fraction at ~28h (peak migration phase)
    to show whether directional migration predicts actual tumour infiltration.
    """
    combined = pd.concat(all_dfs, ignore_index=True)
    # Use 24–32h window as the peak migration phase
    window = combined[(combined["hours"] >= 20) & (combined["hours"] <= 32)]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4),
                             gridspec_kw={"wspace": 0.40})
    fig.suptitle("Migration → Infiltration Correlation  (20–32 h window, 10:1 TIL)",
                 fontsize=10, fontweight="bold")

    pairs = [
        ("chemotaxis_index",        "inside_fraction",
         "Migration Index", "Inside Fraction"),
        ("migration_fraction",       "inside_fraction",
         "Migration Fraction", "Inside Fraction"),
        ("net_accum_rate",           "inside_fraction",
         "Net Accum. Rate (cells/h)", "Inside Fraction"),
    ]

    for ax, (xm, ym, xl, yl) in zip(axes, pairs):
        for exp_meta in EXPERIMENTS:
            sub = window[window["experiment"] == exp_meta["id"]]
            x = sub[xm].dropna()
            y = sub[ym].reindex(x.index).dropna()
            x = x.reindex(y.index)
            if len(x) < 2:
                ax.scatter([], [], label=exp_meta["id"],
                           color=exp_meta["color"], s=40, alpha=0.8)
                continue
            ax.scatter(x, y,
                       color=exp_meta["color"],
                       s=40, alpha=0.8,
                       label=exp_meta["id"],
                       marker=exp_meta["marker"])
            # Regression line
            m, b = np.polyfit(x, y, 1)
            xfit = np.linspace(x.min(), x.max(), 50)
            ax.plot(xfit, m*xfit+b, color=exp_meta["color"], lw=1, ls="--", alpha=0.6)

        ax.set_xlabel(xl, fontsize=8)
        ax.set_ylabel(yl, fontsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7, frameon=False)

    for ext in ("pdf", "png"):
        p = outdir / f"migration_infiltration_correlation.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


def plot_per_experiment_detail(all_dfs: list[pd.DataFrame], outdir: Path):
    """
    One page per experiment: 4 panels showing density_ratio, migration_fraction,
    chemotaxis_index, and net_accum_rate with per-well lines + mean.
    Shows individual well variability (important because TPK039 has only 1 well).
    """
    combined = pd.concat(all_dfs, ignore_index=True)

    for exp_meta in EXPERIMENTS:
        sub = combined[combined["experiment"] == exp_meta["id"]].copy()
        if sub.empty:
            continue

        positions = sub["position"].unique()
        fig, axes = plt.subplots(2, 2, figsize=(10, 7),
                                 gridspec_kw={"hspace":0.45, "wspace":0.38})
        fig.suptitle(f"{exp_meta['id']} — Per-well migration detail  (10:1 TIL)",
                     fontsize=10, fontweight="bold")

        panels = [
            ("density_ratio",      "Density Ratio",          axes[0][0]),
            ("migration_fraction", "Migration Fraction",      axes[0][1]),
            ("chemotaxis_index",   "Migration Index",          axes[1][0]),
            ("net_accum_rate",     "Net Accum. Rate (cells/h)", axes[1][1]),
        ]

        for stem, ylabel, ax in panels:
            if stem not in sub.columns:
                continue
            # Per-well thin lines
            for pos in positions:
                pw = sub[sub["position"] == pos].sort_values("hours")
                ax.plot(pw["hours"], pw[stem],
                        color=exp_meta["color"], lw=0.8, alpha=0.4)

            # Mean ± SEM in bold
            smry = make_summary(sub, ["hours_bin"]).sort_values("hours_bin")
            mc, sc = f"{stem}_mean", f"{stem}_sem"
            if mc in smry.columns:
                x = smry["hours_bin"].values
                y = smry[mc].values
                e = smry[sc].values
                mask = ~np.isnan(y)
                ax.plot(x[mask], y[mask],
                        color=exp_meta["color"], lw=2.2,
                        marker=exp_meta["marker"], ms=6, label="Mean ± SEM")
                ax.fill_between(x[mask], (y-e)[mask], (y+e)[mask],
                                color=exp_meta["color"], alpha=0.18)

            if stem in ("density_ratio",):
                ax.axhline(1.0, color="grey", lw=0.7, ls="--", zorder=0)
            if stem == "chemotaxis_index":
                ax.axhline(0.0, color="grey", lw=0.7, ls="--", zorder=0)
            if stem == "net_accum_rate":
                ax.axhline(0.0, color="grey", lw=0.7, ls="--", zorder=0)

            ax.set_xlabel("Time (h)", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
            ax.set_xlim(-2, 125)
            ax.tick_params(labelsize=7)
            ax.spines[["top","right"]].set_visible(False)
            n_wells = len(positions)
            ax.set_title(f"n = {n_wells} well{'s' if n_wells > 1 else ''}", fontsize=8)

        for ext in ("pdf", "png"):
            p = outdir / f"migration_detail_{exp_meta['id']}.{ext}"
            fig.savefig(p, dpi=150, bbox_inches="tight")
            print(f"Saved {p}")
        plt.close(fig)


# ── Summary statistics table ──────────────────────────────────────────────────

def print_peak_summary(all_dfs: list[pd.DataFrame]):
    """Print a concise table of key migration parameters per experiment."""
    combined = pd.concat(all_dfs, ignore_index=True)
    print("\n" + "="*70)
    print("PEAK MIGRATION SUMMARY  (10:1 TIL, 0–48h window)")
    print("="*70)
    header = f"{'Experiment':<12} {'Peak DR h':>10} {'Max DR':>8} "
    header += f"{'Max MI':>8} {'Max MF':>8} {'Peak IF h':>10} {'Max IF':>8}"
    print(header)
    print("-"*70)

    for exp_meta in EXPERIMENTS:
        sub = combined[
            (combined["experiment"] == exp_meta["id"]) &
            (combined["hours"] <= 48)
        ]
        if sub.empty:
            continue

        def _peak(col):
            vals = sub.groupby("hours_bin")[col].mean().dropna()
            if vals.empty:
                return np.nan, np.nan
            return round(float(vals.idxmax()), 1), round(float(vals.max()), 4)

        h_dr, v_dr = _peak("density_ratio")
        _,    v_ci = _peak("chemotaxis_index")
        _,    v_mf = _peak("migration_fraction")
        h_if, v_if = _peak("inside_fraction")

        print(f"{exp_meta['id']:<12} {h_dr:>10} {v_dr:>8.3f} "
              f"{v_ci:>8.3f} {v_mf:>8.4f} {h_if:>10} {v_if:>8.4f}")
    print("="*70)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    all_dfs = []
    for exp in EXPERIMENTS:
        df = compute_enhanced(exp)
        if df.empty:
            print(f"[WARN] No data for {exp['id']}")
            continue
        # Save per-experiment enhanced CSV
        out = exp["path"] / "migration_enhanced_10_1.csv"
        df.to_csv(out, index=False)
        print(f"Saved {out}  ({len(df)} rows, {df['position'].nunique()} wells)")
        all_dfs.append(df)

    if not all_dfs:
        print("No data found — check experiment paths.")
        return

    # Save combined summary
    combined = pd.concat(all_dfs, ignore_index=True)
    summary  = make_summary(combined, ["experiment", "hours_bin"])
    summary_path = BASE / "Data" / "TPK co-culture" / "migration_enhanced_summary_10_1.csv" \
        if (BASE / "Data").exists() else BASE / "migration_enhanced_summary_10_1.csv"

    # Just save alongside the plots
    outdir = BASE / "Figure"
    summary.to_csv(outdir / "migration_enhanced_summary_10_1.csv", index=False)

    # Plots
    plot_enhanced(all_dfs, outdir)
    plot_correlation_panel(all_dfs, outdir)
    plot_per_experiment_detail(all_dfs, outdir)

    print_peak_summary(all_dfs)
    print("\nDone.")


def main_cell_lines():
    """
    Run enhanced migration analysis for MM231 and BLM cell lines.
    Each experiment has two conditions (mock / TCR-T); they are saved into a
    single per-experiment CSV so plots can compare mock vs TCR-T directly.
    """
    # Group by cell-line id to merge conditions into one CSV per experiment
    from collections import defaultdict
    exp_dfs = defaultdict(list)

    for exp in CELL_LINE_EXPERIMENTS:
        df = compute_enhanced(exp)
        if df.empty:
            print(f"[WARN] No data for {exp['label']}")
            continue
        df["condition"] = exp["condition"]   # "mock" or "tcr"
        df["cell_line"] = exp["id"]
        exp_dfs[exp["id"]].append(df)
        print(f"  {exp['label']}: {len(df)} rows, {df['position'].nunique()} wells")

    for cell_line, dfs in exp_dfs.items():
        combined = pd.concat(dfs, ignore_index=True)
        # Pick output path from the first entry for this cell line
        path = next(e["path"] for e in CELL_LINE_EXPERIMENTS if e["id"] == cell_line)
        out = path / "migration_enhanced_cellline.csv"
        combined.to_csv(out, index=False)
        print(f"Saved {out}  ({len(combined)} rows)")

    print("\nCell line analysis done.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-lines", action="store_true",
                    help="Run on MM231 and BLM cell line experiments only")
    args = ap.parse_args()
    if args.cell_lines:
        main_cell_lines()
    else:
        main()
