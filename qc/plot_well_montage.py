#!/usr/bin/env python3
"""
Plate montage QC for 260717 BLMgp100 ET ratio SH.

Lays the 40 wells out in their plate positions (rows r02-r05 x cols c02-c11)
for one channel at one timepoint, so bad wells / stitching problems are easy
to spot.  Percentile contrast is shared across the plate so wells are
comparable.

Row labels show the T-cell type, column headers show the E:T condition.
"""
from __future__ import annotations
from pathlib import Path
import glob
import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys
_REPO = Path(__file__).resolve().parent.parent
_sys.path.insert(0, str(_REPO / "metadata"))
from well_metadata_etratio import ROW_TCELL, TCELL_LABEL, COL_COND

# Experiment directory holding analysis_output/ — override with --exp-dir
DEFAULT_EXP = (_REPO.parent.parent / "cell line NFAT"
               / "260717 BLMgp100 ET ratio SH")
BASE   = DEFAULT_EXP
A      = BASE / "analysis_output"
OUTDIR = BASE / "Figure" / "qc"

ROWS = ["r02", "r03", "r04", "r05"]
COLS = [f"c{n:02d}" for n in range(2, 12)]
BAD_WELLS = {"r02c11", "r03c03", "r03c11", "r03c05"}   # flagged in QC → red border
CH_CMAP = {"tumor": "Greens", "t_cells": "Blues",
           "cell_death": "Reds", "nfat": "magma"}
DOWN = 6   # downsample factor for display


def timepoint_dirs():
    return sorted(d for d in A.iterdir()
                  if d.is_dir() and d.name[0].isdigit())


def load_well(tp_dir: Path, well: str, channel: str):
    fs = glob.glob(str(tp_dir / well / f"{well}_{channel}_max.tiff"))
    if not fs:
        return None
    a = tifffile.imread(fs[0]).astype(np.float32)
    return a[::DOWN, ::DOWN]


def montage(channel: str, tp_dir: Path, tag: str):
    # gather images + shared contrast
    imgs = {}
    allpx = []
    for r in ROWS:
        for c in COLS:
            im = load_well(tp_dir, r + c, channel)
            if im is not None:
                imgs[r + c] = im
                allpx.append(im.ravel())
    if not imgs:
        print(f"[skip] no {channel} images in {tp_dir.name}")
        return
    stacked = np.concatenate(allpx)
    vmin, vmax = np.percentile(stacked, [2, 99.5])

    fig, axes = plt.subplots(len(ROWS), len(COLS),
                             figsize=(len(COLS) * 1.5, len(ROWS) * 2.3))
    fig.suptitle(f"{channel}  —  {tag}   (contrast {vmin:.0f}-{vmax:.0f})",
                 fontsize=13, fontweight="bold")
    cmap = CH_CMAP.get(channel, "viridis")
    for i, r in enumerate(ROWS):
        for j, c in enumerate(COLS):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            im = imgs.get(r + c)
            if im is not None:
                ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
            else:
                ax.text(0.5, 0.5, "missing", ha="center", va="center",
                        transform=ax.transAxes, color="red", fontsize=7)
            if r + c in BAD_WELLS:
                for s in ax.spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(2.5); s.set_visible(True)
                ax.text(0.5, 0.04, "excluded", ha="center", va="bottom",
                        transform=ax.transAxes, color="red", fontsize=7,
                        fontweight="bold")
            if i == 0:
                cond = COL_COND.get(c, {}).get("cond", "?")
                ax.set_title(f"{c}\n{cond}", fontsize=7)
            if j == 0:
                lab = TCELL_LABEL.get(ROW_TCELL.get(r, ""), r)
                ax.set_ylabel(f"{r}\n{lab}", fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=28)
    fig.tight_layout(rect=(0.02, 0, 1, 0.96))
    p = OUTDIR / f"montage_{channel}_{tag}.png"
    fig.savefig(p, dpi=110, bbox_inches="tight")
    print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--timepoint", default="last",
                    help="'first', 'last', or an index like 3")
    ap.add_argument("--channels", nargs="+",
                    default=["tumor", "t_cells", "cell_death", "nfat"])
    ap.add_argument("--exp-dir", default=None,
                    help="Experiment dir containing analysis_output/")
    args = ap.parse_args()

    if args.exp_dir:
        BASE = Path(args.exp_dir).expanduser().resolve()
        A = BASE / "analysis_output"
        OUTDIR = BASE / "Figure" / "qc"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    tps = timepoint_dirs()
    if args.timepoint == "first":
        tp = tps[0]
    elif args.timepoint == "last":
        tp = tps[-1]
    else:
        tp = tps[int(args.timepoint) - 1]
    tag = tp.name

    for ch in args.channels:
        montage(ch, tp, tag)
