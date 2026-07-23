#!/usr/bin/env python3
"""
plot_nfat_composite.py
======================
4-channel composite fluorescence images across all timepoints.

Two figures:
  1. BLM_wt + BLM_gp100 × 6 timepoints  (gp100-TCR-NFAT T cells)
  2. MM231_wt + MM231_ROPN1 × 6 timepoints (ROPN1-TCR-NFAT T cells)

Channels (false colour):
  tumor    → Green   (#00FF44)
  t_cells  → Cyan    (#00CCFF)
  nfat     → Magenta (#FF00CC)  — NFAT activation signal
  cell_death → Red   (#FF3300)

Layout: rows = groups (2), columns = timepoints (6)
Each panel shows a colour-merged max-projection with tumour mask contour.

Output
------
nfat_composite_BLM.png
nfat_composite_MM231.png
"""
from __future__ import annotations
import re, warnings
from pathlib import Path

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from skimage import measure

# ── paths ──────────────────────────────────────────────────────────────────────
EXPDIR = (Path(__file__).parent.parent.parent.parent.parent /
          "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH")
ADIR   = EXPDIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Representative wells for each group (TCR-NFAT columns c06–c09; use c07)
GROUPS = {
    "BLM": [
        ("BLM_wt",     "r02c07", "BLM-wt"),
        ("BLM_gp100",  "r03c07", "BLM-gp100\n(gp100-TCR-NFAT)"),
    ],
    "MM231": [
        ("MM231_wt",    "r04c07", "MM231-wt"),
        ("MM231_ROPN1", "r05c07", "MM231-ROPN1\n(ROPN1-TCR-NFAT)"),
    ],
}

# Channel colours (RGB, 0-1)
CH_COLORS = {
    "tumor":      np.array([0.00, 1.00, 0.27]),   # green
    "t_cells":    np.array([0.00, 0.80, 1.00]),   # cyan
    "nfat":       np.array([1.00, 0.00, 0.80]),   # magenta
    "cell_death": np.array([1.00, 0.20, 0.00]),   # red
}

# Display percentile stretch per channel
# NFAT: background-subtract first, then stretch to p99.9 of the image
#   (signal is sparse nuclear translocation; bulk p99 ≈ background)
CH_PCTS = {
    "tumor":      (1.0, 99.5),
    "t_cells":    (1.0, 99.5),
    "nfat":       None,        # handled separately (bg-subtract mode)
    "cell_death": (1.0, 99.5),
}

# Weight for each channel in composite (boost fainter signals)
CH_WEIGHT = {
    "tumor":      0.9,
    "t_cells":    0.85,
    "nfat":       1.2,   # boost since signal is sparse
    "cell_death": 1.0,
}


def load_tiff(p: Path) -> np.ndarray | None:
    if not p.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tifffile.imread(p).astype(np.float32)


def stretch(img: np.ndarray, lo_pct: float, hi_pct: float) -> np.ndarray:
    lo = np.percentile(img, lo_pct)
    hi = np.percentile(img, hi_pct)
    if hi <= lo:
        return np.zeros_like(img)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def stretch_nfat(img: np.ndarray) -> np.ndarray:
    """Background-subtract then stretch NFAT sparse nuclear signal.

    NFAT activation appears in a tiny fraction of pixels (< 1%) that are
    significantly brighter than the camera baseline.  Standard percentile
    stretch (p1–p99) misses these because p99 ≈ background.

    Strategy:
      1. Estimate background as p50 (camera offset ~138 ADU).
      2. Subtract background; clip to zero.
      3. Stretch the residual to its p99.5 (captures hot nuclei without
         saturating on very rare extreme outliers).
    """
    bg = np.percentile(img, 50)
    residual = np.clip(img - bg, 0, None)
    hi = np.percentile(residual, 99.5)
    if hi <= 0:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip(residual / hi, 0, 1).astype(np.float32)


def make_composite(tp_dir: Path, pos: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (RGB composite, tumor mask bool)."""
    channels = list(CH_COLORS.keys())
    imgs = {}
    for ch in channels:
        p = tp_dir / pos / f"{pos}_{ch}_max.tiff"
        imgs[ch] = load_tiff(p)

    if all(v is None for v in imgs.values()):
        return None, None

    # Get image shape
    shape = next(v.shape for v in imgs.values() if v is not None)
    rgb = np.zeros((*shape, 3), dtype=np.float32)

    for ch, color in CH_COLORS.items():
        img = imgs[ch]
        if img is None:
            continue
        pcts = CH_PCTS[ch]
        if pcts is None:
            norm = stretch_nfat(img)
        else:
            norm = stretch(img, pcts[0], pcts[1])
        norm = norm * CH_WEIGHT[ch]
        rgb += norm[..., np.newaxis] * color[np.newaxis, np.newaxis, :]

    rgb = np.clip(rgb, 0, 1)

    # Gamma correction for display
    rgb = np.power(rgb, 0.75)

    # Load tumor mask
    mask_path = tp_dir / pos / "masks" / f"{pos}_tumor_mask.tiff"
    mask_raw = load_tiff(mask_path)
    mask = (mask_raw > 0) if mask_raw is not None else None

    return rgb, mask


def get_timepoint_dirs() -> list[tuple[float, Path]]:
    dirs = sorted([d for d in ADIR.iterdir()
                   if d.is_dir() and re.match(r"^\d+_", d.name)],
                  key=lambda d: d.name)
    out = []
    for d in dirs:
        m = re.search(r"_(\d+)p(\d+)h_", d.name)
        h = float(f"{m.group(1)}.{m.group(2)}") if m else float("nan")
        out.append((h, d))
    return out


def plot_family(family: str, group_list: list):
    tp_list = get_timepoint_dirs()
    n_tp  = len(tp_list)
    n_grp = len(group_list)

    fig, axes = plt.subplots(
        n_grp, n_tp,
        figsize=(2.8 * n_tp, 3.0 * n_grp),
        gridspec_kw={"hspace": 0.04, "wspace": 0.04},
    )
    # Ensure 2D
    if n_grp == 1:
        axes = axes[np.newaxis, :]
    if n_tp == 1:
        axes = axes[:, np.newaxis]

    # Column headers (timepoints)
    for ci, (hours, _) in enumerate(tp_list):
        axes[0, ci].set_title(f"{hours:.0f} h", fontsize=9, pad=5, fontweight="bold")

    for ri, (grp_key, pos, grp_lbl) in enumerate(group_list):
        # Row label
        axes[ri, 0].set_ylabel(grp_lbl, fontsize=8, rotation=90,
                                labelpad=6, va="center", ha="right",
                                fontweight="bold")

        for ci, (hours, tp_dir) in enumerate(tp_list):
            ax = axes[ri, ci]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

            rgb, mask = make_composite(tp_dir, pos)

            if rgb is None:
                ax.set_facecolor("#111")
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        fontsize=7, color="#aaa", transform=ax.transAxes)
                continue

            ax.imshow(rgb, interpolation="bilinear")

            # Tumour mask contour (white, thin)
            if mask is not None:
                for contour in measure.find_contours(mask.astype(np.uint8), 0.5):
                    ax.plot(contour[:, 1], contour[:, 0],
                            color="white", lw=0.7, alpha=0.7)

    # Channel legend
    legend_patches = [
        Patch(color=CH_COLORS["tumor"],      label="Tumour (green)"),
        Patch(color=CH_COLORS["t_cells"],    label="T cells (cyan)"),
        Patch(color=CH_COLORS["nfat"],       label="NFAT activation (magenta)"),
        Patch(color=CH_COLORS["cell_death"], label="Cell death (red)"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    title = (
        "BLM-wt & BLM-gp100  ×  gp100-TCR-NFAT T cells" if family == "BLM"
        else "MM231-wt & MM231-ROPN1  ×  ROPN1-TCR-NFAT T cells"
    )
    fig.suptitle(
        f"4-channel composite  ·  {title}\n"
        f"well: {group_list[0][1]}  (representative)",
        fontsize=10, fontweight="bold", y=1.02,
    )

    fig.patch.set_facecolor("#111111")

    fname = f"nfat_composite_{family}"
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=200,
                    bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved {fname}.png")
    plt.close(fig)


def main():
    for family, groups in GROUPS.items():
        print(f"Generating {family} composite ...")
        plot_family(family, groups)
    print("\nDone.")


if __name__ == "__main__":
    main()
