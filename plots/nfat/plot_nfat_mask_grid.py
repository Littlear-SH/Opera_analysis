#!/usr/bin/env python3
"""
plot_nfat_mask_grid.py
======================
Grid overview: rows = timepoints, columns = row_groups.
Each cell shows the tumor channel (max-projection) with the tumour mask
contour overlaid in red — one representative well per group per timepoint.

Output
------
nfat_mask_grid.png / .pdf   (saved to cell line NFAT/Figure/)
"""
from __future__ import annotations
import re
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import tifffile
from skimage import measure

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR   = (Path(__file__).parent.parent.parent.parent.parent /
            "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR     = EXPDIR / "analysis_output"
OUTDIR   = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── layout ─────────────────────────────────────────────────────────────────────
# One representative NFAT well per row_group (c07 = middle of c06–c09)
GROUPS = [
    ("BLM_wt",    "r02", "c07", "BLM-wt"),
    ("BLM_gp100", "r03", "c07", "BLM-gp100"),
    ("MM231_wt",  "r04", "c07", "MM231-wt"),
    ("MM231_ROPN1","r05","c07", "MM231-ROPN1"),
]

# ── helpers ────────────────────────────────────────────────────────────────────

def load_tiff(path: Path) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tifffile.imread(path).astype(np.float32)


def get_timepoint_dirs() -> list[tuple[float, Path]]:
    """Return sorted list of (hours, dir_path) for all processed timepoints."""
    dirs = sorted(
        [d for d in ADIR.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: d.name,
    )
    result = []
    for d in dirs:
        m = re.search(r"_(\d+)p(\d+)h_", d.name)
        hours = float(f"{m.group(1)}.{m.group(2)}") if m else float("nan")
        result.append((hours, d))
    return result


def normalise_display(img: np.ndarray,
                      lo_pct: float = 1.0,
                      hi_pct: float = 99.5) -> np.ndarray:
    """Percentile-clip and scale to [0, 1]."""
    lo = np.percentile(img, lo_pct)
    hi = np.percentile(img, hi_pct)
    if hi <= lo:
        return np.zeros_like(img)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def get_mask_contours(mask: np.ndarray) -> list:
    """Return skimage contours of the binary tumour mask."""
    binary = (mask > 0).astype(np.uint8)
    return measure.find_contours(binary, 0.5)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    tp_list = get_timepoint_dirs()
    n_tp    = len(tp_list)
    n_grp   = len(GROUPS)

    cell_px = 260   # pixels per cell in the figure
    dpi     = 150
    cell_in = cell_px / dpi

    fig_w = cell_in * n_grp + 1.0   # +1 for row labels
    fig_h = cell_in * n_tp  + 0.6   # +0.6 for column headers

    fig, axes = plt.subplots(
        n_tp, n_grp,
        figsize=(fig_w, fig_h),
        gridspec_kw={"hspace": 0.04, "wspace": 0.04},
    )
    # Ensure 2-D array even if n_tp==1 or n_grp==1
    if n_tp == 1:
        axes = axes[np.newaxis, :]
    if n_grp == 1:
        axes = axes[:, np.newaxis]

    # Column headers
    for ci, (_, _, _, lbl) in enumerate(GROUPS):
        axes[0, ci].set_title(lbl, fontsize=9, fontweight="bold", pad=4)

    for ri, (hours, tp_dir) in enumerate(tp_list):
        # Row label on the left
        axes[ri, 0].set_ylabel(f"{hours:.0f} h", fontsize=8,
                               rotation=0, labelpad=32, va="center")

        for ci, (grp_key, row, col, _) in enumerate(GROUPS):
            ax = axes[ri, ci]
            pos = f"{row}{col}"

            # ── load images ──────────────────────────────────────────────────
            img_path  = tp_dir / pos / f"{pos}_tumor_max.tiff"
            mask_path = tp_dir / pos / "masks" / f"{pos}_tumor_mask.tiff"

            img  = load_tiff(img_path)
            mask = load_tiff(mask_path)

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if img is None:
                ax.set_facecolor("#f0f0f0")
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)
                continue

            # ── display ──────────────────────────────────────────────────────
            display = normalise_display(img)
            ax.imshow(display, cmap="Greens", vmin=0, vmax=1,
                      interpolation="antialiased", aspect="equal")

            # ── mask contour ─────────────────────────────────────────────────
            if mask is not None:
                contours = get_mask_contours(mask)
                for c in contours:
                    ax.plot(c[:, 1], c[:, 0],
                            color="#FF3333", lw=0.8, alpha=0.9)

            # ── area annotation ──────────────────────────────────────────────
            if mask is not None:
                frac = (mask > 0).mean() * 100
                ax.text(0.97, 0.03, f"{frac:.1f}%",
                        ha="right", va="bottom", fontsize=5.5,
                        color="white", transform=ax.transAxes,
                        bbox=dict(boxstyle="round,pad=0.15", fc="#333333",
                                  alpha=0.55, lw=0))

    fig.suptitle(
        "Tumour mask overview  ·  TCR-NFAT wells (c07)  ·  all timepoints × groups",
        fontsize=10, fontweight="bold", y=1.01,
    )

    for ext in ("pdf", "png"):
        out = OUTDIR / f"nfat_mask_grid.{ext}"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
