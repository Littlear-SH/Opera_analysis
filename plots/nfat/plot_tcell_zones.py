#!/usr/bin/env python3
"""
plot_tcell_zones.py
===================
T-cell functional metrics in the same format as nfat_BLM_zones.png.

3 panels per figure: Migration | Infiltration | Killing
2 group centres: wt vs antigen-specific tumour line
Within each group: bars per timepoint (light → dark gradient)
Mean ± SEM; individual well dots jittered.

Outputs
-------
tcell_zones_BLM.png / .pdf
tcell_zones_MM231.png / .pdf
"""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import sem as scipy_sem, ttest_ind

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── config ─────────────────────────────────────────────────────────────────────
NFAT_COLS = {"c06", "c07", "c08", "c09"}

FAMILIES = {
    "BLM": {
        "groups":      ["BLM_wt",    "BLM_gp100"],
        "labels":      ["BLM-wt",    "BLM-gp100"],
        "colors":      ["#888888",   "#E63946"],
        "title":       "BLM-wt  vs  BLM-gp100  ·  gp100-TCR-NFAT T cells",
    },
    "MM231": {
        "groups":      ["MM231_wt",  "MM231_ROPN1"],
        "labels":      ["MM231-wt",  "MM231-ROPN1"],
        "colors":      ["#457B9D",   "#2A9D8F"],
        "title":       "MM231-wt  vs  MM231-ROPN1  ·  ROPN1-TCR-NFAT T cells",
    },
}

SNAPS    = [0, 12, 24, 48, 72, 96]
SNAP_TOL = 6.0
BAR_W    = 0.22

# Timepoint colour gradient (light → dark per family colour, adapted below)
# We use a neutral blue-grey ramp so it works for both families
TP_COLORS = {
    0:  "#D0E8F5",
    12: "#93C4E0",
    24: "#4A90C4",
    48: "#1F5F8B",
    72: "#0D3A5C",
    96: "#061E30",
}


def is_nfat_well(pos: str) -> bool:
    m = re.search(r"c(\d+)", pos)
    return bool(m and f"c{int(m.group(1)):02d}" in NFAT_COLS)


def get_snap(df: pd.DataFrame, target_h: float, tol: float = SNAP_TOL) -> pd.DataFrame:
    sub = df[(df["hours"] - target_h).abs() <= tol].copy()
    if sub.empty:
        return sub
    sub["_d"] = (df["hours"] - target_h).abs() if "hours" in df.columns else 0
    return sub.sort_values("_d").drop_duplicates(subset=["position"]).drop(columns=["_d"])


# ── data loaders ───────────────────────────────────────────────────────────────

def load_death() -> pd.DataFrame:
    df = pd.read_csv(ADIR / "tumor_death_metrics.csv")
    df = df[df["position"].apply(is_nfat_well)].copy()
    base = (df[df["hours"] < 1]
            .groupby("position")["death_sum_per_0h_area"]
            .mean().rename("base0"))
    df = df.join(base, on="position")
    # killing_fc confounded by tumor growth — use death per CURRENT area instead
    df["killing_fc"]          = df["death_sum_per_0h_area"] / df["base0"]
    df["death_per_curr_area"] = (df["death_intensity_sum"]
                                 / df["tumor_area_px"].replace(0, np.nan))
    # 0h-normalise per_curr_area so it starts at 1
    base2 = (df[df["hours"] < 1]
             .groupby("position")["death_per_curr_area"]
             .mean().rename("base2"))
    df = df.join(base2, on="position")
    df["killing"] = df["death_per_curr_area"] / df["base2"]
    return df


def load_residence() -> pd.DataFrame:
    df = pd.read_csv(ADIR / "tcell_residence_metrics.csv")
    return df[df["position"].apply(is_nfat_well)].copy()


def load_migration() -> pd.DataFrame:
    df = pd.read_csv(ADIR / "tcell_migration_metrics.csv")
    return df[df["position"].apply(is_nfat_well)].copy()


# ── plotting ───────────────────────────────────────────────────────────────────

def draw_zones_figure(family: str, cfg: dict,
                      df_death: pd.DataFrame,
                      df_res:   pd.DataFrame,
                      df_mig:   pd.DataFrame):

    groups  = cfg["groups"]
    labels  = cfg["labels"]
    colors  = cfg["colors"]
    title   = cfg["title"]

    panels = [
        ("T-cell migration\n(density ratio:\ntoward-tumour / away-from-tumour sector)",
         df_mig,   "density_ratio",    1.0),
        ("T-cell infiltration\n(fraction of T cells\ninside tumour, 0–1)",
         df_res,   "inside_fraction",  None),
        ("Tumour killing\n(death / current tumour area,\nnorm. to 0 h)",
         df_death, "killing",          1.0),
    ]
    panels = [(lbl, df, col, ref) for lbl, df, col, ref in panels
              if col in df.columns]

    n_panels = len(panels)
    if n_panels == 0:
        print(f"[{family}] No valid panels, skipping.")
        return

    n_grp = len(groups)
    n_tp  = len(SNAPS)
    offsets = np.linspace(-(n_tp - 1) * BAR_W / 2,
                           (n_tp - 1) * BAR_W / 2, n_tp)
    GROUP_CENTRES = np.arange(n_grp, dtype=float) * 1.5
    rng = np.random.default_rng(42)

    # Compute y-max per panel (shared within panel across groups/timepoints)
    y_maxes = []
    for _, df, col, _ in panels:
        all_means = []
        for grp in groups:
            for snap in SNAPS:
                sub = get_snap(df[df["row_group"] == grp], snap)
                v = sub[col].dropna().values if not sub.empty else np.array([])
                if len(v):
                    all_means.append(v.mean() + (scipy_sem(v) if len(v)>1 else 0))
        y_maxes.append(max(all_means) * 1.25 if all_means else 1.0)

    fig, axes = plt.subplots(
        1, n_panels,
        figsize=(4.8 * n_panels, 5.0),
        gridspec_kw={"wspace": 0.38},
        squeeze=False,
    )
    fig.suptitle(title + "\n(TCR-NFAT wells only  ·  mean ± SEM  ·  dots = individual wells)",
                 fontsize=10, fontweight="bold", y=1.03)

    for ci, (panel_lbl, df, col, ref_line) in enumerate(panels):
        ax = axes[0][ci]
        ax.set_title(panel_lbl, fontsize=9, fontweight="bold", pad=6)

        df_grp = df[df["row_group"].isin(groups)].copy()

        for gi, (grp, grp_lbl, grp_col) in enumerate(zip(groups, labels, colors)):
            gc = GROUP_CENTRES[gi]
            df_g = df_grp[df_grp["row_group"] == grp]

            for ti, snap in enumerate(SNAPS):
                sub = get_snap(df_g, snap)
                v   = sub[col].dropna().values if not sub.empty else np.array([])
                x   = gc + offsets[ti]
                tp_clr = TP_COLORS[snap]
                tp_lbl = f"{snap} h" if gi == 0 else "_"

                if len(v) == 0:
                    continue

                mean = v.mean()
                se   = float(scipy_sem(v)) if len(v) > 1 else 0.0

                ax.bar(x, mean, width=BAR_W * 0.88,
                       color=tp_clr, alpha=0.92,
                       edgecolor=grp_col, linewidth=0.8,
                       zorder=2, label=tp_lbl)
                ax.errorbar(x, mean, yerr=se, fmt="none",
                            color="#222", capsize=2.5, lw=1.0, zorder=3)
                jit = rng.uniform(-BAR_W * 0.18, BAR_W * 0.18, len(v))
                ax.scatter(x + jit, v, s=16,
                           color=tp_clr, edgecolors=grp_col,
                           linewidths=0.5, alpha=0.90, zorder=4)

            # Group label below x-axis
            ax.text(gc, -y_maxes[ci] * 0.10, grp_lbl,
                    ha="center", va="top", fontsize=9,
                    fontweight="bold", color=grp_col)

            # Group shading
            shade = "#f5f5f5" if gi % 2 == 0 else "#eeeeee"
            ax.axvspan(gc - 0.60, gc + 0.60, color=shade, zorder=0, alpha=0.55)

        # Reference line (e.g. density_ratio=1 or killing=1)
        if ref_line is not None:
            ax.axhline(ref_line, color="#aaa", lw=0.8, ls="--", zorder=1)

        ax.set_xticks([])
        ax.set_xlim(GROUP_CENTRES[0] - 0.68, GROUP_CENTRES[-1] + 0.68)
        ax.set_ylim(0, y_maxes[ci])
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7.5)

        if ci == 0:
            ax.set_ylabel("Value", fontsize=8)

        # Group colour legend strip at top
        for gi, (grp, grp_lbl, grp_col) in enumerate(zip(groups, labels, colors)):
            ax.plot([], [], color=grp_col, lw=4, label=f"― {grp_lbl}")

    # Timepoint legend on first panel
    axes[0][0].legend(
        fontsize=7.5, frameon=False,
        title="Timepoint", title_fontsize=8,
        loc="upper left",
    )
    # Group colour legend on last panel
    for gi, (grp_lbl, grp_col) in enumerate(zip(labels, colors)):
        axes[0][-1].plot([], [], color=grp_col, lw=4, label=grp_lbl)
    axes[0][-1].legend(
        fontsize=8, frameon=False,
        title="Group", title_fontsize=8,
        loc="upper right",
    )

    fname = f"tcell_zones_{family}"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=160, bbox_inches="tight")
        print(f"Saved {fname}.{ext}")
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    df_death = load_death()
    df_res   = load_residence()
    df_mig   = load_migration()

    for family, cfg in FAMILIES.items():
        print(f"Generating {family} ...")
        draw_zones_figure(family, cfg, df_death, df_res, df_mig)

    print("\nDone.")


if __name__ == "__main__":
    main()
