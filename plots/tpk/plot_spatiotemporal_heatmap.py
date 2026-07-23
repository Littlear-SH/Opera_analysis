#!/usr/bin/env python3
"""
Spatiotemporal T-cell density heatmap — 3 TPK patients.
X axis: time (h)
Y axis: distance from tumor center (μm, binned)
Color:  T-cell density (cells / 1000 px²), normalized per patient to [0,1]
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
from scipy import ndimage

BASE   = Path(__file__).parent.parent.parent.parent
OUTDIR = BASE / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = [
    {"id": "Patient #1", "label": "Patient #1",
     "adir":      BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "mask_adir": BASE / "260123 TPK039 co-culture SH" / "analysis_output",
     "well": "r04c07", "color": "#457B9D"},
    {"id": "Patient #2", "label": "Patient #2",
     "adir":      BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "mask_adir": BASE / "260130 TPK072 co-culture SH" / "analysis_output",
     "well": "r04c02", "color": "#2A9D8F"},
    {"id": "Patient #3", "label": "Patient #3",
     "adir":      BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "mask_adir": BASE / "260116 TPK077 co-culture SH" / "analysis_output",
     "well": "r04c04", "color": "#E63946"},
]

MAX_HOURS   = float("inf")
DIST_BINS   = np.arange(0, 901, 60)   # 0-900 px in 60px steps (~60µm per bin at 10×)
DIST_LABELS = (DIST_BINS[:-1] + DIST_BINS[1:]) / 2


def tp_hours(name):
    m = re.search(r"_(\d+)p(\d+)h", name)
    return float(f"{m.group(1)}.{m.group(2)}") if m else float("inf")


def get_timepoints(adir, max_h):
    dirs = sorted(
        [d for d in adir.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: tp_hours(d.name)
    )
    return [(d, tp_hours(d.name)) for d in dirs if tp_hours(d.name) <= max_h]


def get_tumor_center(mask_adir, well):
    """Return (row, col) centroid of tumor mask from first available timepoint."""
    tp_dirs = sorted(
        [d for d in mask_adir.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: tp_hours(d.name)
    )
    for tp_dir in tp_dirs:
        for search_dir in [tp_dir / well / "masks", tp_dir / well]:
            if not search_dir.exists():
                continue
            candidates = list(search_dir.glob("*tumor_mask*"))
            if candidates:
                m = tifffile.imread(str(candidates[0])).astype(bool)
                if m.any():
                    cy, cx = ndimage.center_of_mass(m)
                    return (cy, cx)
    return None


def get_tcell_distances(mask_adir, tp_dir_name, well, tumor_center):
    """Return array of distances (px) of each T cell centroid to tumor center."""
    wm_dir = mask_adir / "watershed_masks"
    tp_idx = tp_dir_name.split("_")[0]
    mask_dir = wm_dir / f"{tp_idx}_{well}"
    if not mask_dir.exists():
        return np.array([])
    candidates = list(mask_dir.glob("*tcell*mask*"))
    if not candidates:
        return np.array([])
    m = tifffile.imread(str(candidates[0]))
    labels = np.unique(m[m > 0])
    if len(labels) == 0:
        return np.array([])
    centroids = np.array(ndimage.center_of_mass(m > 0, m, labels))
    cy, cx = tumor_center
    dists = np.sqrt((centroids[:, 0] - cy)**2 + (centroids[:, 1] - cx)**2)
    return dists


def build_heatmap(exp):
    adir      = exp["adir"]
    mask_adir = exp["mask_adir"]
    well      = exp["well"]
    timepoints = get_timepoints(adir, MAX_HOURS)

    # Get tumor center from full analysis_output (masks always there)
    tumor_center = get_tumor_center(mask_adir, well)
    if tumor_center is None:
        print(f"[WARN] No tumor mask for {exp['id']}")
        return None, None

    hours_list  = []
    density_mat = []

    for tp_dir, h in timepoints:
        if h == 0:
            continue  # skip t=0, cells not settled
        dists = get_tcell_distances(mask_adir, tp_dir.name, well, tumor_center)
        if len(dists) == 0:
            counts = np.zeros(len(DIST_LABELS))
        else:
            counts, _ = np.histogram(dists, bins=DIST_BINS)
        # Normalize by ring area (annulus area = π(r2²-r1²))
        areas = np.pi * (DIST_BINS[1:]**2 - DIST_BINS[:-1]**2)
        density = counts / (areas / 1000)  # cells per 1000 px²
        hours_list.append(h)
        density_mat.append(density)

    if not hours_list:
        return None, None

    mat = np.array(density_mat).T   # shape: (dist_bins, time)
    # Normalize each row (distance band) to [0,1] for visual clarity
    row_max = mat.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1
    mat_norm = mat / row_max

    return np.array(hours_list), mat_norm


def make_heatmap_figure():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5),
                             gridspec_kw={"wspace": 0.35})
    fig.suptitle("T-cell Density vs Distance from Tumor — Spatiotemporal",
                 fontsize=10, fontweight="bold", y=1.02)

    for ax, exp in zip(axes, EXPERIMENTS):
        hours, mat = build_heatmap(exp)
        if hours is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        # Build cell edges: each cell spans [h, next_h], last cell gets +4h
        h_edges = np.append(hours, hours[-1] + (hours[-1] - hours[-2]))
        y_edges = DIST_BINS

        im = ax.pcolormesh(h_edges, y_edges, mat,
                           cmap="YlOrRd", shading="flat", vmin=0, vmax=1)

        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel("Distance from tumor center (px)", fontsize=8)
        ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        ax.set_xlim(h_edges[0], hours[-1])   # stop at last data point, no phantom 120h
        ax.tick_params(labelsize=7)
        plt.colorbar(im, ax=ax, label="Norm. density", shrink=0.85)

    for ext in ("pdf","png"):
        p = OUTDIR / f"spatiotemporal_heatmap.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


def make_heatmap_equalwidth():
    """Equal-width version: every timepoint occupies the same column width."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5),
                             gridspec_kw={"wspace": 0.35})
    fig.suptitle("T-cell Density vs Distance from Tumor — Equal Width",
                 fontsize=10, fontweight="bold", y=1.02)

    for ax, exp in zip(axes, EXPERIMENTS):
        hours, mat = build_heatmap(exp)
        if hours is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        n = len(hours)
        x_edges = np.arange(n + 1)   # 0,1,2,...,n
        y_edges  = DIST_BINS

        im = ax.pcolormesh(x_edges, y_edges, mat,
                           cmap="YlOrRd", shading="flat", vmin=0, vmax=1)

        # Label ticks with actual hours
        step = max(1, n // 8)
        tick_pos    = np.arange(0, n, step) + 0.5
        _vhours = [0,4,8,12,16,20,24,28,32,36,40,44,48,72,96,120]
        tick_labels = [f"{int(min(_vhours, key=lambda v: abs(v - hours[i])))}" for i in range(0, n, step)]
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, fontsize=7)

        ax.set_xlabel("Time (h)", fontsize=8)
        ax.set_ylabel("Distance from tumor center (px)", fontsize=8)
        ax.set_title(exp["label"], fontsize=9, fontweight="bold")
        ax.set_xlim(0, n)
        ax.tick_params(labelsize=7)
        plt.colorbar(im, ax=ax, label="Norm. density", shrink=0.85)

    for ext in ("pdf","png"):
        p = OUTDIR / f"spatiotemporal_heatmap_equalwidth.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight"); print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    if args.mini:
        for exp in EXPERIMENTS:
            if exp["id"] in ("Patient #1", "Patient #3"):
                exp["adir"] = Path(str(exp["adir"]).replace(
                    "analysis_output", "analysis_output_mini"))
                # mask_adir always stays as full analysis_output (masks not in mini)
        MAX_HOURS = 96.0

    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)

    make_heatmap_figure()
    make_heatmap_equalwidth()
    print("Done.")
