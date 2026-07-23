#!/usr/bin/env python3
"""
plot_nfat_mask_qc.py
====================
QC comparison of tumour mask strategies across all timepoints.

3-column layout:
  (A) Fluorescence image + v1 mask (red)   — original fluorescence-based segmentation
  (B) Fluorescence image + BF mask (cyan)  — new brightfield-derived mask in context
  (C) Brightfield image + BF mask (cyan)   — BF signal quality check

Timepoints without a BF counterpart (11h) show v2 adaptive mask in column B/C.

Outputs
-------
nfat_mask_qc_{group}.png   (one figure per group)
"""
from __future__ import annotations
import re, warnings
from pathlib import Path

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import filters as skf, morphology, measure
from scipy import ndimage as ndi

# ── paths ──────────────────────────────────────────────────────────────────────
BASE   = Path(__file__).parent.parent.parent.parent.parent / "cell line NFAT"
EXPDIR = BASE / "260605 BLM_MM231_HD2595_NFAT SH"
BF_DIR = BASE / "260605 BLM_MM231_HD2595_NFAT_BF SH"
ADIR   = EXPDIR / "analysis_output"
BF_ADIR = BF_DIR / "analysis_output"
OUTDIR = EXPDIR.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

BF_MATCH_TOL = 3.0   # hours

GROUPS = [
    ("BLM_wt",     "r02", "c07", "BLM-wt"),
    ("BLM_gp100",  "r03", "c07", "BLM-gp100"),
    ("MM231_wt",   "r04", "c07", "MM231-wt"),
    ("MM231_ROPN1","r05", "c07", "MM231-ROPN1"),
]

# ── segmentation helpers ───────────────────────────────────────────────────────

def normalize_image(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32)
    lo  = np.percentile(img, 2)
    hi  = np.percentile(img, 99.7)
    if hi <= lo:
        return np.zeros_like(img)
    return np.clip((img - lo) / (hi - lo), 0, 1)


def segment_v1(img: np.ndarray) -> np.ndarray:
    """Current strategy: thresh_factor=0.45, closing=20, largest only."""
    norm = normalize_image(img)
    blurred = skf.gaussian(norm, sigma=2.0)
    otsu = skf.threshold_otsu(blurred)
    mask = blurred > (otsu * 0.45)
    mask = morphology.binary_closing(mask, morphology.disk(20))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, min_size=500)
    labeled = measure.label(mask)
    if labeled.max() == 0:
        return np.zeros_like(mask)
    counts = np.bincount(labeled.ravel()); counts[0] = 0
    mask = labeled == counts.argmax()
    return morphology.binary_dilation(mask, morphology.disk(5))


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Fill the convex hull of all True pixels in mask."""
    from skimage.morphology import convex_hull_image
    if not mask.any():
        return mask
    return convex_hull_image(mask)


def segment_v2(img: np.ndarray, hours: float) -> np.ndarray:
    """Improved: time-adaptive Gaussian sigma + lower threshold.

    Large sigma blurs the image over ~3σ px, effectively merging scattered
    cells without needing a large closing disk or convex hull.
    Convex hull is intentionally NOT used — irregular tumour spread would
    produce straight-line boundaries through empty background.

    Timepoint strategy:
      0–24h : sigma=3,  factor=0.45 — compact spheroid, same as v1
      24–48h: sigma=8,  factor=0.38 — moderate spread
      48h+  : sigma=12, factor=0.30 — diffuse cells, larger final dilation
    """
    if hours < 24:
        sigma, factor, final_dil = 3.0, 0.45, 5
    elif hours < 48:
        sigma, factor, final_dil = 5.0, 0.40, 8
    else:
        sigma, factor, final_dil = 8.0, 0.33, 15

    norm    = normalize_image(img)
    blurred = skf.gaussian(norm, sigma=sigma)
    otsu    = skf.threshold_otsu(blurred)
    mask    = blurred > (otsu * factor)
    mask    = morphology.binary_closing(mask, morphology.disk(12))
    mask    = ndi.binary_fill_holes(mask)
    mask    = morphology.remove_small_objects(mask, min_size=300)

    # Keep largest component only — avoids distant outliers inflating hull
    labeled = measure.label(mask)
    if labeled.max() == 0:
        return np.zeros_like(mask)
    counts   = np.bincount(labeled.ravel()); counts[0] = 0
    combined = (labeled == counts.argmax())
    combined = ndi.binary_fill_holes(combined)
    return morphology.binary_dilation(combined, morphology.disk(final_dil))


def segment_v3(img: np.ndarray, hours: float,
               prior_mask: np.ndarray | None) -> np.ndarray:
    """Propagation: v2 result, but constrained to dilated prior mask.
    If prior_mask is None, falls back to v2."""
    v2 = segment_v2(img, hours)
    if prior_mask is None or hours < 12:
        return v2
    # Expand prior mask by 150px to define search ROI (cells spread further at late tp)
    dil_px = 100 if hours < 48 else 150
    roi = morphology.binary_dilation(prior_mask.astype(bool), morphology.disk(dil_px))
    # Union of v2 within ROI + any piece of v2 that overlaps with dilated prior
    v2_in_roi  = v2 & roi
    v2_in_roi  = ndi.binary_fill_holes(v2_in_roi)
    # Also include v2 pixels not in ROI if they're large enough
    # (prevents losing a fragment that migrated far)
    v2_out_roi = v2 & ~roi
    v2_out_roi = morphology.remove_small_objects(v2_out_roi, min_size=2000)
    return v2_in_roi | v2_out_roi


def load_tiff(p: Path) -> np.ndarray | None:
    if p is None or not p.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tifffile.imread(p).astype(np.float32)


def display_norm(img: np.ndarray) -> np.ndarray:
    lo = np.percentile(img, 1)
    hi = np.percentile(img, 99.5)
    return np.clip((img - lo) / max(hi - lo, 1), 0, 1)


def contour_lines(mask: np.ndarray) -> list:
    return measure.find_contours(mask.astype(np.uint8), 0.5)


def get_timepoint_dirs(adir: Path = ADIR) -> list[tuple[float, Path]]:
    dirs = sorted([d for d in adir.iterdir()
                   if d.is_dir() and re.match(r"^\d+_", d.name)],
                  key=lambda d: d.name)
    out = []
    for d in dirs:
        m = re.search(r"_(\d+)p(\d+)h_", d.name)
        h = float(f"{m.group(1)}.{m.group(2)}") if m else float("nan")
        out.append((h, d))
    return out


def find_bf_tp(hours: float, bf_tps: list[tuple[float, Path]]) -> Path | None:
    """Return BF timepoint dir closest to `hours`, or None if beyond tolerance."""
    best, best_d = None, float("inf")
    for bh, bd in bf_tps:
        d = abs(bh - hours)
        if d < best_d:
            best_d, best = d, bd
    return best if best_d <= BF_MATCH_TOL else None


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    tp_list = get_timepoint_dirs(ADIR)
    bf_tps  = get_timepoint_dirs(BF_ADIR) if BF_ADIR.exists() else []
    n_tp = len(tp_list)
    COLS = [
        "Fluorescence + v1 (orig, red)",
        "Fluorescence + BF mask (cyan)",
        "Brightfield + BF mask (cyan)",
    ]
    n_ver = len(COLS)

    for grp_key, row, col, grp_lbl in GROUPS:
        pos = f"{row}{col}"
        print(f"Processing {grp_lbl} ({pos}) ...")

        fig, axes = plt.subplots(
            n_tp, n_ver,
            figsize=(4.5 * n_ver, 3.8 * n_tp),
            gridspec_kw={"hspace": 0.06, "wspace": 0.04},
        )
        if n_tp == 1: axes = axes[np.newaxis, :]
        fig.suptitle(
            f"Tumour mask QC — {grp_lbl} ({pos})  ·  "
            "v1=fluorescence original | BF=brightfield-derived mask",
            fontsize=10, fontweight="bold", y=1.01,
        )
        for ci, ttl in enumerate(COLS):
            axes[0, ci].set_title(ttl, fontsize=8, pad=4)

        for ri, (hours, tp_dir) in enumerate(tp_list):
            img_path = tp_dir / pos / f"{pos}_tumor_max.tiff"
            img = load_tiff(img_path)

            axes[ri, 0].set_ylabel(f"{hours:.0f} h", fontsize=8,
                                   rotation=0, labelpad=28, va="center")
            for ax in axes[ri]:
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values(): sp.set_visible(False)

            # ── v1 original fluorescence mask (recomputed) ─────────────────
            if img is None:
                for ax in axes[ri]:
                    ax.set_facecolor("#eee")
                    ax.text(0.5, 0.5, "missing", ha="center", va="center",
                            fontsize=7, color="#aaa", transform=ax.transAxes)
                continue

            disp_fl = display_norm(img)
            mask_v1 = segment_v1(img)

            axes[ri, 0].imshow(disp_fl, cmap="Greens", vmin=0, vmax=1)
            for c in contour_lines(mask_v1):
                axes[ri, 0].plot(c[:,1], c[:,0], "#FF3333", lw=0.9, alpha=0.9)
            pct1 = mask_v1.mean() * 100
            axes[ri, 0].text(0.97, 0.03, f"{pct1:.1f}%", ha="right", va="bottom",
                             fontsize=5.5, color="white", transform=axes[ri,0].transAxes,
                             bbox=dict(boxstyle="round,pad=0.15",fc="#333",alpha=0.55,lw=0))

            # ── BF mask (loaded from BF analysis_output / NFAT masks dir) ──
            bf_tp_dir = find_bf_tp(hours, bf_tps)

            # Load BF-derived mask: either from BF folder or from NFAT masks dir
            mask_bf = None
            if bf_tp_dir is not None:
                bf_mask_path = bf_tp_dir / pos / "masks" / f"{pos}_tumor_mask_bf.tiff"
                raw = load_tiff(bf_mask_path)
                if raw is not None:
                    mask_bf = raw > 0

            # Fallback: use v2 adaptive for timepoints without BF
            has_bf = mask_bf is not None
            if not has_bf:
                mask_bf = segment_v2(img, hours)

            # Col 1: fluorescence image + BF mask
            axes[ri, 1].imshow(disp_fl, cmap="Greens", vmin=0, vmax=1)
            bf_color = "#00DDDD" if has_bf else "#FF9900"
            for c in contour_lines(mask_bf):
                axes[ri, 1].plot(c[:,1], c[:,0], bf_color, lw=0.9, alpha=0.9)
            pct_bf = mask_bf.mean() * 100
            tag = "BF" if has_bf else "v2"
            axes[ri, 1].text(0.97, 0.03, f"{pct_bf:.1f}% [{tag}]", ha="right", va="bottom",
                             fontsize=5.5, color="white", transform=axes[ri,1].transAxes,
                             bbox=dict(boxstyle="round,pad=0.15",fc="#333",alpha=0.55,lw=0))

            # Col 2: BF image + BF mask
            bf_img = None
            if bf_tp_dir is not None:
                bf_img = load_tiff(bf_tp_dir / pos / f"{pos}_brightfield_max.tiff")

            if bf_img is not None:
                # Invert BF for display (tumor = dark → show as bright)
                bg_val = np.percentile(bf_img, 85)
                inv_bf = np.clip(bg_val - bf_img, 0, None)
                disp_bf = display_norm(inv_bf)
                axes[ri, 2].imshow(disp_bf, cmap="gray", vmin=0, vmax=1)
                for c in contour_lines(mask_bf if has_bf else segment_v2(img, hours)):
                    axes[ri, 2].plot(c[:,1], c[:,0], "#00DDDD", lw=0.9, alpha=0.9)
                axes[ri, 2].text(0.97, 0.03, "BF (inverted)", ha="right", va="bottom",
                                 fontsize=5.5, color="white", transform=axes[ri,2].transAxes,
                                 bbox=dict(boxstyle="round,pad=0.15",fc="#333",alpha=0.55,lw=0))
            else:
                axes[ri, 2].set_facecolor("#222")
                axes[ri, 2].text(0.5, 0.5, "no BF", ha="center", va="center",
                                 fontsize=7, color="#aaa", transform=axes[ri,2].transAxes)

        fname = f"nfat_mask_qc_{grp_key}"
        for ext in ("pdf", "png"):
            fig.savefig(OUTDIR / f"{fname}.{ext}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {fname}.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
