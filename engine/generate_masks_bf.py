#!/usr/bin/env python3
"""
generate_masks_bf.py
====================
Generate tumour masks from brightfield images.

In brightfield the tumour spheroid ABSORBS light → appears DARK.
Background (empty well) = bright (high ADU).

Strategy
--------
1. Invert the image:  inv = background_level - img  (dark tumour → bright)
2. Gaussian smooth (sigma=3)
3. Otsu threshold on inverted image
4. Morphological closing + fill holes + remove small objects
5. Keep the largest connected component
6. Save mask to BF analysis_output AND copy to matching NFAT analysis_output

The BF and NFAT experiments were acquired on the same plate:
  BF  timepoints:  0.0h, 22.55h, 46.77h, 71.06h, 94.98h
  NFAT timepoints: 0.0h,         22.51h, 46.83h, 71.04h, 95.03h
  (11h NFAT timepoint has no BF equivalent — fluorescence mask used there)

Matching: nearest BF timepoint within MATCH_TOL hours is used.

Usage
-----
python3 generate_masks_bf.py [--overwrite]
"""
from __future__ import annotations
import re, warnings
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import filters as skf, morphology, measure

# ── paths ──────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent.parent.parent.parent / "cell line NFAT"
BF_DIR     = BASE / "260605 BLM_MM231_HD2595_NFAT_BF SH"
NFAT_DIR   = BASE / "260605 BLM_MM231_HD2595_NFAT SH"
BF_ADIR    = BF_DIR  / "analysis_output"
NFAT_ADIR  = NFAT_DIR / "analysis_output"

MATCH_TOL  = 3.0   # hours — max difference to match BF ↔ NFAT timepoints

# Segmentation parameters (BF-specific)
BF_GAUSSIAN_SIGMA = 3.0
BF_THRESH_FACTOR  = 0.55   # Otsu multiplier on inverted image
BF_CLOSING_DISK   = 20
BF_MIN_SIZE       = 500
BF_FINAL_DILATION = 8

# ── helpers ────────────────────────────────────────────────────────────────────

def load_tiff(p: Path) -> np.ndarray | None:
    if not p.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tifffile.imread(p).astype(np.float32)


def get_tp_dirs(adir: Path) -> list[tuple[float, Path]]:
    dirs = sorted([d for d in adir.iterdir()
                   if d.is_dir() and re.match(r"^\d+_", d.name)],
                  key=lambda d: d.name)
    result = []
    for d in dirs:
        m = re.search(r"_(\d+)p(\d+)h_", d.name)
        h = float(f"{m.group(1)}.{m.group(2)}") if m else float("nan")
        result.append((h, d))
    return result


def segment_bf(img: np.ndarray) -> np.ndarray:
    """Segment tumour from brightfield image (dark = tumour)."""
    # Estimate background from the brightest 30% of pixels
    bg = np.percentile(img, 85)

    # Invert: make tumour bright
    inv = np.clip(bg - img, 0, None).astype(np.float32)

    # Normalize inverted image to 0-1
    hi = np.percentile(inv, 99.5)
    if hi <= 0:
        return np.zeros(img.shape, dtype=bool)
    inv_norm = np.clip(inv / hi, 0, 1)

    # Gaussian smooth + Otsu threshold
    blurred = skf.gaussian(inv_norm, sigma=BF_GAUSSIAN_SIGMA)
    try:
        otsu = skf.threshold_otsu(blurred)
    except ValueError:
        otsu = 0.1
    mask = blurred > (otsu * BF_THRESH_FACTOR)

    # Morphological cleanup
    mask = morphology.binary_closing(mask, morphology.disk(BF_CLOSING_DISK))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, min_size=BF_MIN_SIZE)

    # Keep largest component only
    labeled = measure.label(mask)
    if labeled.max() == 0:
        return np.zeros_like(mask)
    counts = np.bincount(labeled.ravel()); counts[0] = 0
    mask = labeled == counts.argmax()
    mask = ndi.binary_fill_holes(mask)
    return morphology.binary_dilation(mask, morphology.disk(BF_FINAL_DILATION))


# ── main ───────────────────────────────────────────────────────────────────────

def main(overwrite: bool = False):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    overwrite = args.overwrite

    bf_tps   = get_tp_dirs(BF_ADIR)
    nfat_tps = get_tp_dirs(NFAT_ADIR)

    if not bf_tps:
        print("No BF timepoint directories found. Run process_opera_generic.py first.")
        return

    # Build BF hour → dir lookup
    print(f"BF timepoints:   {[round(h,1) for h,_ in bf_tps]}")
    print(f"NFAT timepoints: {[round(h,1) for h,_ in nfat_tps]}")
    print()

    # Process each BF timepoint and copy masks to matching NFAT timepoint
    n_saved = 0
    for bf_h, bf_tp in bf_tps:
        # Find matching NFAT timepoint
        nfat_match = None
        for nfat_h, nfat_tp in nfat_tps:
            if abs(nfat_h - bf_h) <= MATCH_TOL:
                nfat_match = (nfat_h, nfat_tp)
                break

        if nfat_match is None:
            print(f"[BF {bf_h:.1f}h] No matching NFAT timepoint within {MATCH_TOL}h — skipping")
            continue

        nfat_h, nfat_tp = nfat_match
        print(f"[BF {bf_h:.1f}h] → NFAT {nfat_h:.1f}h  ({bf_tp.name} → {nfat_tp.name})")

        # Find all positions in this BF timepoint
        pos_dirs = [d for d in bf_tp.iterdir() if d.is_dir()]
        for pos_dir in sorted(pos_dirs):
            pos = pos_dir.name
            bf_img_path = pos_dir / f"{pos}_brightfield_max.tiff"
            if not bf_img_path.exists():
                continue

            img = load_tiff(bf_img_path)
            if img is None:
                continue

            # Save mask in BF analysis_output
            bf_masks_dir = pos_dir / "masks"
            bf_masks_dir.mkdir(exist_ok=True)
            bf_mask_path = bf_masks_dir / f"{pos}_tumor_mask_bf.tiff"

            # Save mask in corresponding NFAT analysis_output
            nfat_pos_masks = nfat_tp / pos / "masks"
            nfat_mask_path = nfat_pos_masks / f"{pos}_tumor_mask.tiff"

            if not overwrite and nfat_mask_path.exists():
                # Check if existing mask was already BF-derived (skip if so)
                # We overwrite only if forced or mask is older than BF image
                if bf_img_path.stat().st_mtime <= nfat_mask_path.stat().st_mtime:
                    continue

            mask = segment_bf(img)
            mask_uint8 = (mask.astype(np.uint8) * 255)

            # Write to BF folder
            tifffile.imwrite(bf_mask_path, mask_uint8, compression="zlib")

            # Write to NFAT folder (overwrites fluorescence-based mask)
            if nfat_pos_masks.exists():
                tifffile.imwrite(nfat_mask_path, mask_uint8, compression="zlib")
                n_saved += 1

        print(f"  → {n_saved} masks written so far")

    print(f"\nDone. Total masks written to NFAT analysis_output: {n_saved}")
    print("\nNext step: re-run analysis scripts to update metrics with BF masks:")
    print("  python3 analyze_tumor_death_generic.py ...")
    print("  python3 analyze_tcell_residence_generic.py ...")
    print("  python3 analyze_nfat_generic.py ...")


if __name__ == "__main__":
    main()
