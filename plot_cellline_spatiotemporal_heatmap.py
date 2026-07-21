#!/usr/bin/env python3
"""
Spatiotemporal T-cell density heatmap — MM231 & BLM cell lines.

Layout: 2 rows (MM231, BLM) × 2 columns (Mock T cells, TCR-specific T cells)
Each panel: X = time (h), Y = distance from tumor center (px), color = norm. density

For each condition, the density matrix is computed per well then averaged across wells.
"""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy import ndimage

BASE_CL = Path(__file__).parent.parent.parent / "cell line"
OUTDIR  = BASE_CL / "Figure" / "comparison"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── Experiment config ─────────────────────────────────────────────────────────

EXPERIMENTS = [
    {
        "id":    "MM231",
        "label": "MM231 (ROPN1)",
        "adir":  BASE_CL / "250917 MM231 co-culture SH" / "analysis_output",
        "conditions": [
            {"key": "mock", "label": "Mock T cells",
             "wells": ["r03c07", "r03c08", "r03c09", "r03c11"],
             "color": "#457B9D"},
            {"key": "tcr",  "label": "ROPN1 TCR-T cells",
             "wells": ["r04c07", "r04c08", "r04c10", "r04c11"],
             "color": "#E76F51"},
        ],
    },
    {
        "id":    "BLM",
        "label": "BLM (gp100)",
        "adir":  BASE_CL / "251114 BLM co-culture PB SH" / "analysis_output_full_1788",
        "conditions": [
            {"key": "mock", "label": "Mock T cells",
             "wells": ["r03c07", "r03c08", "r03c09", "r03c10"],
             "color": "#457B9D"},
            {"key": "tcr",  "label": "gp100 TCR-T cells",
             "wells": ["r04c07", "r04c08", "r04c09", "r04c10"],
             "color": "#8338EC"},
        ],
    },
]

MAX_HOURS   = 50.0
STEP_HOURS  = 4.0          # keep only timepoints on the 4h grid
STEP_TOL    = 2.5          # ±2.5h tolerance for snapping
DIST_BINS   = np.arange(0, 901, 60)   # 0–900 px in 60px steps
DIST_LABELS = (DIST_BINS[:-1] + DIST_BINS[1:]) / 2

# ── Helpers ───────────────────────────────────────────────────────────────────

def tp_hours(name: str) -> float:
    m = re.search(r"_(\d+)p(\d+)h", name)
    return float(f"{m.group(1)}.{m.group(2)}") if m else float("inf")


def snap_to_4h(h: float) -> float:
    """Snap h to nearest multiple of 4h; return nan if outside tolerance."""
    grid = np.arange(0, MAX_HOURS + STEP_HOURS, STEP_HOURS)
    nearest = grid[np.argmin(np.abs(grid - h))]
    return float(nearest) if abs(nearest - h) <= STEP_TOL else float("nan")


def get_timepoints(adir: Path, max_h: float):
    dirs = sorted(
        [d for d in adir.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: tp_hours(d.name)
    )
    # Keep only timepoints that snap to the 4h grid
    result = []
    seen_bins = set()
    for d in dirs:
        h = tp_hours(d.name)
        if h > max_h:
            continue
        snapped = snap_to_4h(h)
        if np.isnan(snapped) or snapped in seen_bins:
            continue
        seen_bins.add(snapped)
        result.append((d, snapped))
    return result


def get_tumor_center(adir: Path, well: str):
    """Return (row, col) centroid of tumor mask, scanning timepoints from first."""
    for tp_dir, _ in get_timepoints(adir, MAX_HOURS):
        mask_path = tp_dir / well / "masks" / f"{well}_tumor_mask.tiff"
        if mask_path.exists():
            m = tifffile.imread(str(mask_path)).astype(bool)
            if m.any():
                cy, cx = ndimage.center_of_mass(m)
                return (cy, cx)
    return None


def get_tcell_distances(adir: Path, tp_dir: Path, well: str, tumor_center):
    """
    Return distances (px) of each T-cell centroid to tumor_center.
    Try watershed_masks first, fall back to per-well masks.
    """
    cy, cx = tumor_center
    # Primary: watershed_masks
    tp_idx = tp_dir.name.split("_")[0]
    wm_dir = adir / "watershed_masks" / f"{tp_idx}_{well}"
    if wm_dir.exists():
        candidates = list(wm_dir.glob("*tcell*mask*"))
        if candidates:
            m = tifffile.imread(str(candidates[0]))
            labels = np.unique(m[m > 0])
            if len(labels):
                cents = np.array(ndimage.center_of_mass(m > 0, m, labels))
                return np.sqrt((cents[:, 0] - cy)**2 + (cents[:, 1] - cx)**2)
    # Fallback: per-well masks folder
    mask_path = tp_dir / well / "masks" / f"{well}_tcell_mask.tiff"
    if mask_path.exists():
        m = tifffile.imread(str(mask_path)).astype(bool)
        if m.any():
            labeled, _ = ndimage.label(m)
            labels = np.unique(labeled[labeled > 0])
            if len(labels):
                cents = np.array(ndimage.center_of_mass(m, labeled, labels))
                return np.sqrt((cents[:, 0] - cy)**2 + (cents[:, 1] - cx)**2)
    return np.array([])


def build_well_heatmap(adir: Path, well: str):
    """
    Build (hours, density_matrix) for one well.
    density_matrix shape: (n_dist_bins,) per timepoint → stacked into (n_dist, n_tp).
    """
    tumor_center = get_tumor_center(adir, well)
    if tumor_center is None:
        print(f"  [WARN] No tumor mask: {well}")
        return None, None

    tps = [(tp, h) for tp, h in get_timepoints(adir, MAX_HOURS) if h > 0]
    hours_list, density_list = [], []
    for tp_dir, h in tps:
        dists = get_tcell_distances(adir, tp_dir, well, tumor_center)
        if len(dists) == 0:
            counts = np.zeros(len(DIST_LABELS))
        else:
            counts, _ = np.histogram(dists, bins=DIST_BINS)
        areas = np.pi * (DIST_BINS[1:]**2 - DIST_BINS[:-1]**2)
        density = counts / (areas / 1000)   # cells / 1000 px²
        hours_list.append(h)
        density_list.append(density)

    if not hours_list:
        return None, None
    mat = np.array(density_list).T  # (n_dist, n_tp)
    return np.array(hours_list), mat


def build_condition_heatmap(adir: Path, wells: list):
    """
    Average normalised density matrices across wells.
    Returns (hours_array, avg_norm_matrix).
    """
    all_hours, all_mats = None, []
    for well in wells:
        hours, mat = build_well_heatmap(adir, well)
        if hours is None:
            continue
        if all_hours is None:
            all_hours = hours
        # Normalise each well's matrix independently (row = distance band)
        row_max = mat.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1
        all_mats.append(mat / row_max)

    if not all_mats:
        return None, None
    avg = np.nanmean(np.stack(all_mats, axis=0), axis=0)
    return all_hours, avg


# ── Plotting ──────────────────────────────────────────────────────────────────

def draw_panel(ax, hours, mat, title, cmap="YlOrRd"):
    """Draw one heatmap panel."""
    if hours is None:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, fontsize=9)
        ax.set_title(title, fontsize=9, fontweight="bold")
        return None

    # Build pcolormesh edges
    if len(hours) > 1:
        dt = hours[-1] - hours[-2]
    else:
        dt = 4
    h_edges = np.append(hours, hours[-1] + dt)
    y_edges = DIST_BINS

    im = ax.pcolormesh(h_edges, y_edges, mat,
                       cmap=cmap, shading="flat", vmin=0, vmax=1)
    ax.set_xlim(hours[0], hours[-1])
    ax.set_xlabel("Time (h)", fontsize=8)
    ax.set_ylabel("Distance from\ntumor center (px)", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=7)
    return im


def make_figure():
    n_rows = len(EXPERIMENTS)
    n_cols = 2   # mock | TCR-T
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(10, 4.5 * n_rows),
                             gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    fig.suptitle("T-cell Spatiotemporal Distribution — Cell Lines\n"
                 "(Average across wells; density normalised per distance band)",
                 fontsize=10, fontweight="bold", y=1.01)

    for row, exp in enumerate(EXPERIMENTS):
        adir = exp["adir"]
        for col, cond in enumerate(exp["conditions"]):
            ax = axes[row, col]
            print(f"{exp['id']} / {cond['label']}: {cond['wells']}")
            hours, mat = build_condition_heatmap(adir, cond["wells"])
            title = f"{exp['label']}\n{cond['label']}"
            im = draw_panel(ax, hours, mat, title)
            if im is not None:
                plt.colorbar(im, ax=ax, label="Norm. T-cell density",
                             shrink=0.85, pad=0.02)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"cellline_spatiotemporal_heatmap.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


def make_figure_equalwidth():
    """Equal-width version: every timepoint same column width."""
    n_rows = len(EXPERIMENTS)
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(10, 4.5 * n_rows),
                             gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    fig.suptitle("T-cell Spatiotemporal Distribution — Cell Lines (Equal Width)\n"
                 "(Average across wells; density normalised per distance band)",
                 fontsize=10, fontweight="bold", y=1.01)

    for row, exp in enumerate(EXPERIMENTS):
        adir = exp["adir"]
        for col, cond in enumerate(exp["conditions"]):
            ax = axes[row, col]
            hours, mat = build_condition_heatmap(adir, cond["wells"])
            title = f"{exp['label']}\n{cond['label']}"
            if hours is None:
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_title(title, fontsize=9, fontweight="bold")
                continue
            n = len(hours)
            x_edges = np.arange(n + 1)
            im = ax.pcolormesh(x_edges, DIST_BINS, mat,
                               cmap="YlOrRd", shading="flat", vmin=0, vmax=1)
            # Label ticks
            step = max(1, n // 8)
            tick_pos = np.arange(0, n, step) + 0.5
            tick_labels = [f"{hours[i]:.0f}" for i in range(0, n, step)]
            ax.set_xticks(tick_pos)
            ax.set_xticklabels(tick_labels, fontsize=7)
            ax.set_xlim(0, n)
            ax.set_xlabel("Time (h)", fontsize=8)
            ax.set_ylabel("Distance from\ntumor center (px)", fontsize=8)
            ax.set_title(title, fontsize=9, fontweight="bold")
            ax.tick_params(labelsize=7)
            plt.colorbar(im, ax=ax, label="Norm. T-cell density",
                         shrink=0.85, pad=0.02)

    for ext in ("pdf", "png"):
        p = OUTDIR / f"cellline_spatiotemporal_heatmap_equalwidth.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--no-equalwidth", action="store_true",
                    help="Skip equal-width version")
    args = ap.parse_args()
    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)

    make_figure()
    if not args.no_equalwidth:
        make_figure_equalwidth()
    print("\nDone.")
