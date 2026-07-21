#!/usr/bin/env python3

"""
Generic T-cell Residence / Infiltration Analysis.
Counts watershed cells inside vs outside tumor masks.

Metrics computed
----------------
1. inside_fraction          : inside / (inside + outside)
                              [biased — denominator depends on partial field-of-view]
2. inside_density           : inside / current_tumor_area_px
                              [normalises by current mask, but mask shrinks over time]
3. inside_per_0h_tumor_area : inside / 0h_tumor_area_px
                              [stable denominator — recommended primary metric]
4. tumor_area_fraction      : current_tumor_area / 0h_tumor_area
                              [tracks how much tumor remains]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import tifffile
import pandas as pd
from skimage import measure
from skimage.morphology import binary_dilation, disk

from utils import load_config, parse_timepoints, ensure_dir


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_mask(path: Path) -> np.ndarray:
    mask = tifffile.imread(path) > 0
    if mask.ndim == 3:
        mask = np.max(mask, axis=0)
    return mask.astype(bool)


def collect_0h_tcell_masks(timepoints: list, base_dir: Path) -> dict:
    """
    Map position -> Path of the 0h T-cell cluster mask.
    Rejects full-frame artefact masks (area > 10%).
    Falls back to earliest non-0h timepoint if needed.
    """
    MAX_FRACTION = 0.10

    def _try_tp(info: dict) -> dict:
        result = {}
        tp_dir = info["output_subdir"]
        p_masks = tp_dir / "position_masks.csv"
        if not p_masks.exists():
            return result
        df = pd.read_csv(p_masks)
        for _, row in df.iterrows():
            pos = row["position"]
            c_mask_rel = row.get("t_cell_cluster0h_mask_path")
            mask_rel = (
                c_mask_rel
                if (c_mask_rel and not pd.isna(c_mask_rel))
                else (row.get("t_cell_mask") or row.get("t_cell_mask_path"))
            )
            if not mask_rel or pd.isna(mask_rel):
                continue
            for root in [base_dir, base_dir.parent]:
                p = root / str(mask_rel)
                if p.exists():
                    m = tifffile.imread(p) > 0
                    if m.size > 0 and m.mean() > MAX_FRACTION:
                        break  # artefact
                    result[pos] = p
                    break
        return result

    data = {}
    for info in [tp for tp in timepoints if abs(tp["hours_from_start"]) < 0.1]:
        data.update(_try_tp(info))

    if data:
        return data

    for info in sorted(timepoints, key=lambda x: x["hours_from_start"]):
        if abs(info["hours_from_start"]) < 0.1:
            continue
        candidates = _try_tp(info)
        if candidates:
            print(f"  Residence: using t={info['hours_from_start']:.2f}h as exclusion zone reference.")
            data.update(candidates)
            return data
    return data


def collect_0h_tumor_areas(timepoints: list, base_dir: Path) -> dict:
    """
    Map position -> (tumor_mask_0h_bool, area_px) from the 0h timepoint.
    Used as the stable denominator for infiltration normalisation.
    """
    t0_infos = sorted(
        [tp for tp in timepoints if abs(tp["hours_from_start"]) < 0.1],
        key=lambda x: x["hours_from_start"],
    )
    if not t0_infos:
        t0_infos = [min(timepoints, key=lambda x: x["hours_from_start"])]

    data = {}
    for info in t0_infos:
        tp_dir = info["output_subdir"]
        p_masks = tp_dir / "position_masks.csv"
        if not p_masks.exists():
            continue
        df = pd.read_csv(p_masks)
        for _, row in df.iterrows():
            pos = row["position"]
            if pos in data:
                continue
            tumor_rel = row.get("tumor_mask")
            if not tumor_rel or str(tumor_rel) == "nan":
                continue
            tumor_path = base_dir / tumor_rel
            if not tumor_path.exists():
                continue
            mask = ensure_mask(tumor_path)
            area = int(mask.sum())
            if area > 0:
                data[pos] = (mask, area)
    return data


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def _detect_base(base_dir: Path, summary_path: Path) -> Path:
    import csv as _csv
    try:
        with open(summary_path, newline="") as f:
            for row in _csv.DictReader(f):
                if row.get("output_subdir", "").startswith(base_dir.name):
                    return base_dir.parent
                break
    except Exception:
        pass
    return base_dir


def analyze(base_dir: Path, analysis_dir: Path, output_csv: Path, config: dict):
    summary_path = analysis_dir / "run_summary.csv"
    effective_base = _detect_base(base_dir, summary_path)
    timepoints = parse_timepoints(summary_path, effective_base)

    watershed_csv = analysis_dir / "tcell_watershed_counts.csv"
    if not watershed_csv.exists():
        print("Watershed counts not found — run watershed_generic.py first.")
        return

    df_ws = pd.read_csv(watershed_csv)
    ws_map = {
        (int(r["time_index"]), r["position"]): r["watershed_mask_path"]
        for _, r in df_ws.iterrows()
    }

    row_t_cell_types = config.get("row_t_cell_types", {})

    # 0h T-cell cluster masks (for exclusion zone)
    masks_0h_tcell = collect_0h_tcell_masks(timepoints, effective_base)
    exclusion_cache: dict[str, np.ndarray] = {}

    # 0h tumor masks (for stable area denominator)
    ref_0h_tumor = collect_0h_tumor_areas(timepoints, effective_base)
    print(f"0h tumor reference loaded for {len(ref_0h_tumor)} positions.")

    records = []

    for info in timepoints:
        timepoint_dir = info["output_subdir"]
        pos_masks = timepoint_dir / "position_masks.csv"
        if not pos_masks.exists():
            continue

        df_masks = pd.read_csv(pos_masks)

        for _, row in df_masks.iterrows():
            pos_name = row["position"]

            # Skip wells with no T-cells
            row_code = pos_name[:3]
            if row_t_cell_types.get(row_code) == "none":
                continue

            key = (info["index"], pos_name)
            if key not in ws_map:
                continue

            ws_path = effective_base / ws_map[key]
            tumor_rel = row.get("tumor_mask")
            if pd.isna(tumor_rel) or not tumor_rel:
                continue
            tumor_path = effective_base / tumor_rel

            if not ws_path.exists() or not tumor_path.exists():
                continue

            current_tumor_mask = ensure_mask(tumor_path)
            current_area = int(current_tumor_mask.sum())
            ws_labels = tifffile.imread(ws_path)

            # Exclusion zone (dilated 0h T-cell cluster)
            exclusion_mask = None
            if pos_name in masks_0h_tcell:
                if pos_name not in exclusion_cache:
                    m0 = ensure_mask(masks_0h_tcell[pos_name])
                    exclusion_cache[pos_name] = binary_dilation(m0, disk(50))
                exclusion_mask = exclusion_cache[pos_name]

            # Count T-cells inside / outside tumor
            props = measure.regionprops(ws_labels)
            inside = outside = excluded = 0

            for prop in props:
                r, c = int(prop.centroid[0]), int(prop.centroid[1])

                if exclusion_mask is not None:
                    re = min(r, exclusion_mask.shape[0] - 1)
                    ce = min(c, exclusion_mask.shape[1] - 1)
                    if exclusion_mask[re, ce]:
                        excluded += 1
                        continue

                rt = min(r, current_tumor_mask.shape[0] - 1)
                ct = min(c, current_tumor_mask.shape[1] - 1)
                if current_tumor_mask[rt, ct]:
                    inside += 1
                else:
                    outside += 1

            valid_total = inside + outside

            # 0h tumor area denominator
            if pos_name in ref_0h_tumor:
                _, area_0h = ref_0h_tumor[pos_name]
            else:
                area_0h = current_area if current_area > 0 else 1

            records.append({
                "time_index":              info["index"],
                "hours":                   info["hours_from_start"],
                "position":                pos_name,
                "row_group":               row.get("row_group", ""),
                # counts
                "inside_count":            inside,
                "outside_count":           outside,
                "excluded_count":          excluded,
                "total_count":             valid_total,
                # tumor areas
                "tumor_area_px":           current_area,
                "tumor_area_0h_px":        area_0h,
                "tumor_area_fraction":     round(current_area / area_0h, 6),
                # Metric 1 — fraction of visible T-cells inside (field-of-view biased)
                "inside_fraction":         inside / valid_total if valid_total > 0 else 0.0,
                # Metric 2 — density inside current mask (shrinks with tumor)
                "inside_density":          inside / current_area if current_area > 0 else 0.0,
                # Metric 3 — inside count / 0h tumor area (recommended)
                "inside_per_0h_tumor_area": inside / area_0h,
            })

    if not records:
        print("No records produced.")
        return

    df = pd.DataFrame(records)
    ensure_dir(analysis_dir)
    out_path = analysis_dir / output_csv
    df.to_csv(out_path, index=False)
    print(f"Saved residence metrics to {out_path}")
    print(f"Columns: {df.columns.tolist()}")


def main():
    parser = argparse.ArgumentParser(description="Analyze T-cell Residence — multi-metric")
    parser.add_argument("--config",       type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir",     type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--output-csv",   type=Path, default="tcell_residence_metrics.csv")

    args = parser.parse_args()
    config = load_config(args.config)
    analyze(
        args.base_dir.resolve(),
        (args.base_dir / args.analysis_dir).resolve(),
        args.output_csv,
        config,
    )


if __name__ == "__main__":
    main()
