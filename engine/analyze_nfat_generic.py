#!/usr/bin/env python3
"""
analyze_nfat_generic.py
=======================
Quantifies NFAT reporter (Alexa 568 / ch04) signal per well × timepoint,
broken down by three spatial zones relative to the tumour mask:

  Zone 1 — inside_tumor   : pixels within the tumour mask
                             → T cells that infiltrated and are being activated
                               in direct contact with tumour cells

  Zone 2 — peritumoral    : pixels in a ring PERI_PX wide around the tumour mask
                             → T cells approaching / engaging the tumour boundary
                               (migration zone)

  Zone 3 — distal         : everything else
                             → T cells far from the tumour

For each zone the following metrics are computed:
  nfat_act_sum_<zone>    total Alexa-568 signal above NFAT_FIXED_THRESH (400 ADU)
  nfat_act_px_<zone>     number of pixels above threshold
  nfat_mean_<zone>       mean Alexa-568 intensity (all pixels in zone)

Plus whole-field summary metrics (unchanged from before).

PERI_PX (default 200 px) controls the width of the peri-tumoral ring.
At 10x with the Opera Phenix pixel size (~0.65 µm) 200 px ≈ 130 µm.

Output
------
analysis_output/nfat_activation_metrics.csv
"""
from __future__ import annotations
import argparse
import csv
import re
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import tifffile
from utils import load_config

MOCK_COLS        = {"c02", "c03", "c04", "c05"}
NFAT_COLS        = {"c06", "c07", "c08", "c09"}
POSITION_RE      = re.compile(r"^(r\d{2})(c\d{2})$", re.IGNORECASE)
NFAT_FIXED_THRESH = 400.0    # ADU — separates real NFAT signal from camera background
PERI_PX          = 200       # pixels — width of peri-tumoral migration zone


def tcell_treatment(position: str) -> str:
    m = POSITION_RE.match(position)
    col = m.group(2).lower() if m else ""
    if col in MOCK_COLS:
        return "mock"
    if col in NFAT_COLS:
        return "NFAT"
    return "unknown"


def load_image(path: Path) -> np.ndarray | None:
    if not path or not path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tifffile.imread(path).astype(np.float32)


def align(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    return a[:h, :w], b[:h, :w]


def zone_metrics(img: np.ndarray, mask: np.ndarray,
                 thresh: float = NFAT_FIXED_THRESH) -> dict:
    """Compute NFAT metrics for pixels where mask is True."""
    px = img[mask]
    above = px[px > thresh]
    return {
        "nfat_act_sum":  float(above.sum()),
        "nfat_act_px":   int(len(above)),
        "nfat_mean":     float(px.mean()) if px.size > 0 else float("nan"),
    }


def analyse_well(nfat_path: Path, tumor_mask_path: Path | None) -> dict | None:
    nfat = load_image(nfat_path)
    if nfat is None:
        return None

    flat = nfat.flatten()
    result: dict = {
        # whole-field
        "nfat_mean_field":   float(nfat.mean()),
        "nfat_p99_field":    float(np.percentile(flat, 99)),
        "nfat_max_field":    float(flat.max()),
        "nfat_act_sum_field": float(flat[flat > NFAT_FIXED_THRESH].sum()),
        "nfat_act_px_field":  int((flat > NFAT_FIXED_THRESH).sum()),
        # zone defaults (NaN until mask loaded)
        "nfat_act_sum_inside":      float("nan"),
        "nfat_act_px_inside":       float("nan"),
        "nfat_mean_inside":         float("nan"),
        "nfat_act_sum_peritumoral": float("nan"),
        "nfat_act_px_peritumoral":  float("nan"),
        "nfat_mean_peritumoral":    float("nan"),
        "nfat_act_sum_distal":      float("nan"),
        "nfat_act_px_distal":       float("nan"),
        "nfat_mean_distal":         float("nan"),
        "tumor_area_px":            0,
        "peritumoral_area_px":      0,
        "nfat_threshold":           NFAT_FIXED_THRESH,
        "peri_px":                  PERI_PX,
    }

    tmask_raw = load_image(tumor_mask_path)
    if tmask_raw is None:
        return result

    nfat_a, tmask_a = align(nfat, tmask_raw)
    inside = tmask_a > 0           # Zone 1: inside tumour

    # Distance from every pixel to the nearest tumour pixel
    # distance_transform_edt computes distance on the *background* (False pixels)
    dist_from_tumor = distance_transform_edt(~inside)   # 0 inside tumour, >0 outside

    # Zone 2: peri-tumoral ring (0 < dist <= PERI_PX)
    peritumoral = (dist_from_tumor > 0) & (dist_from_tumor <= PERI_PX)

    # Zone 3: distal (dist > PERI_PX)
    distal = dist_from_tumor > PERI_PX

    result["tumor_area_px"]       = int(inside.sum())
    result["peritumoral_area_px"] = int(peritumoral.sum())

    for zone_name, zone_mask in [
        ("inside",      inside),
        ("peritumoral", peritumoral),
        ("distal",      distal),
    ]:
        m = zone_metrics(nfat_a, zone_mask)
        result[f"nfat_act_sum_{zone_name}"] = m["nfat_act_sum"]
        result[f"nfat_act_px_{zone_name}"]  = m["nfat_act_px"]
        result[f"nfat_mean_{zone_name}"]    = m["nfat_mean"]

    return result


def main():
    parser = argparse.ArgumentParser(description="NFAT spatial activation analysis")
    parser.add_argument("--base-dir",     required=True)
    parser.add_argument("--config",       required=True)
    parser.add_argument("--analysis-dir", required=True)
    args = parser.parse_args()

    analysis_dir = Path(args.analysis_dir)
    config       = load_config(Path(args.config))

    if "nfat" not in config.get("channel_labels", {}).values():
        print("[NFAT] No 'nfat' channel label in config — skipping.")
        return

    row_groups = config.get("row_groups", {})

    timepoint_dirs = sorted(
        [d for d in analysis_dir.iterdir()
         if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: d.name,
    )
    if not timepoint_dirs:
        print("[NFAT] No timepoint directories found.")
        return

    rows_out: list[dict] = []

    for tp_dir in timepoint_dirs:
        m = re.search(r"_(\d+)p(\d+)h_", tp_dir.name)
        hours = float(f"{m.group(1)}.{m.group(2)}") if m else float("nan")

        for pos_dir in sorted(tp_dir.iterdir()):
            pos = pos_dir.name
            if not POSITION_RE.match(pos):
                continue

            nfat_files = list(pos_dir.glob("*_nfat_max.tiff"))
            if not nfat_files:
                continue

            # Tumor mask: per-well, per-timepoint first, then fall back to 0h
            tmask = pos_dir / "masks" / f"{pos}_tumor_mask.tiff"
            if not tmask.exists():
                tmask = (analysis_dir / timepoint_dirs[0].name /
                         pos / "masks" / f"{pos}_tumor_mask.tiff")

            metrics = analyse_well(nfat_files[0], tmask)
            if metrics is None:
                continue

            row_code = POSITION_RE.match(pos).group(1)
            rows_out.append({
                "position":        pos,
                "hours":           round(hours, 2),
                "row_group":       row_groups.get(row_code, "unknown"),
                "tcell_treatment": tcell_treatment(pos),
                **metrics,
            })

    if not rows_out:
        print("[NFAT] No data collected.")
        return

    fieldnames = [
        "position", "hours", "row_group", "tcell_treatment",
        # whole-field
        "nfat_mean_field", "nfat_p99_field", "nfat_max_field",
        "nfat_act_sum_field", "nfat_act_px_field",
        # spatial zones
        "nfat_act_sum_inside",      "nfat_act_px_inside",      "nfat_mean_inside",
        "nfat_act_sum_peritumoral", "nfat_act_px_peritumoral", "nfat_mean_peritumoral",
        "nfat_act_sum_distal",      "nfat_act_px_distal",      "nfat_mean_distal",
        # areas
        "tumor_area_px", "peritumoral_area_px",
        "nfat_threshold", "peri_px",
    ]

    out_path = analysis_dir / "nfat_activation_metrics.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[NFAT] Saved {len(rows_out)} rows → {out_path}")

    # Quick summary
    import pandas as pd
    df = pd.read_csv(out_path)
    print("\nNFAT act. sum by zone (NFAT T-cell wells only):")
    nfat_only = df[df["tcell_treatment"] == "NFAT"]
    print(nfat_only.groupby(["row_group", "hours"])[
        ["nfat_act_sum_inside", "nfat_act_sum_peritumoral", "nfat_act_sum_distal"]
    ].mean().round(0).to_string())


if __name__ == "__main__":
    main()
