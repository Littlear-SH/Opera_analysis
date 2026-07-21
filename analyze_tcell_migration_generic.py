#!/usr/bin/env python3

"""
Generic T-cell Migration Analysis (V3 Logic).
Implements sector-based density ratio analysis.

Method:
  1. Use 0h T-cell cluster centroid as sector apex.
  2. Find left/right tangent angles from that centroid to the tumor boundary.
  3. Define the "between" sector (A+B cone pointing toward tumor), radius = dist to tumor centroid.
  4. Exclude tumor mask and dilated 0h cluster from both regions.
  5. Compute T-cell density inside vs outside the sector.
  6. Report density_ratio = between_density / outside_density.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from skimage import measure
from skimage.morphology import binary_dilation, disk

from utils import load_config, parse_timepoints, split_position, ensure_dir

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def compute_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
    """Return centroid of the largest connected component in a binary mask."""
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)
    if not props:
        return None
    return np.array(props[0].centroid, dtype=float)


def ensure_mask(path: Path) -> np.ndarray:
    mask = tifffile.imread(path) > 0
    if mask.ndim != 2:
        raise ValueError(f"Mask at {path} is not 2D")
    return mask


def find_tumor_contact_angles(
    tumor_mask: np.ndarray,
    tcell_centroid: np.ndarray,
    tumor_centroid: np.ndarray,
) -> Tuple[Optional[float], Optional[float]]:
    """
    Return (left_angle, right_angle) — the angular span of the tumor as seen
    from the T-cell centroid, expressed relative to the T-cell→tumor axis (0°).
    Negative = left of axis, positive = right of axis.
    """
    ref_vector = tumor_centroid - tcell_centroid
    ref_angle = np.degrees(np.arctan2(ref_vector[0], ref_vector[1]))

    tumor_boundary = measure.find_contours(tumor_mask.astype(float), 0.5)
    if not tumor_boundary:
        return None, None

    boundary_points = np.vstack(tumor_boundary)  # (r, c)
    vectors = boundary_points - tcell_centroid

    angles_relative = []
    for vec in vectors:
        angle_abs = np.degrees(np.arctan2(vec[0], vec[1]))
        angle_rel = angle_abs - ref_angle
        angle_rel = ((angle_rel + 180) % 360) - 180
        angles_relative.append(angle_rel)

    angles_relative = np.array(angles_relative)
    return float(np.min(angles_relative)), float(np.max(angles_relative))


def create_sector_mask(
    shape: Tuple[int, int],
    center: np.ndarray,
    start_angle: float,
    end_angle: float,
    radius: float,
    exclude_mask: Optional[np.ndarray] = None,
    ref_angle: float = 0.0,
) -> np.ndarray:
    """
    Create a boolean mask for a circular sector.
    Angles are in degrees, relative to ref_angle (absolute).
    """
    h, w = shape
    start_abs_rad = np.radians(ref_angle + start_angle)
    end_abs_rad   = np.radians(ref_angle + end_angle)

    y, x = np.ogrid[:h, :w]
    dy = y - center[0]
    dx = x - center[1]

    dist   = np.sqrt(dx**2 + dy**2)
    angles = (np.arctan2(dy, dx) + 2 * np.pi) % (2 * np.pi)

    s = (start_abs_rad + 2 * np.pi) % (2 * np.pi)
    e = (end_abs_rad   + 2 * np.pi) % (2 * np.pi)

    if s <= e:
        angle_mask = (angles >= s) & (angles <= e)
    else:
        angle_mask = (angles >= s) | (angles <= e)

    sector = (dist <= radius) & angle_mask
    if exclude_mask is not None:
        sector = sector & (~exclude_mask)
    return sector


def count_tcells_in_mask(watershed_mask: np.ndarray, region_mask: np.ndarray) -> int:
    """Count distinct T-cell labels (watershed components) whose centroid falls in region_mask."""
    # Clip to common shape if sizes differ (occasional 1-2 px mismatch between timepoints)
    if watershed_mask.shape != region_mask.shape:
        h = min(watershed_mask.shape[0], region_mask.shape[0])
        w = min(watershed_mask.shape[1], region_mask.shape[1])
        watershed_mask = watershed_mask[:h, :w]
        region_mask    = region_mask[:h, :w]

    if watershed_mask.dtype == bool or watershed_mask.max() <= 1:
        # Binary fallback — count connected components inside region
        clipped = watershed_mask.astype(bool) & region_mask
        return int(measure.label(clipped).max())

    region_labels = np.unique(watershed_mask[region_mask])
    region_labels = region_labels[region_labels > 0]
    return len(region_labels)


# ---------------------------------------------------------------------------
# V3 core analysis
# ---------------------------------------------------------------------------

def analyze_migration_v3(
    tumor_mask: np.ndarray,
    tcell_centroid: np.ndarray,      # 0h T-cell cluster centroid
    tumor_centroid: np.ndarray,
    watershed_mask: np.ndarray,
    tcell_mask_0h: Optional[np.ndarray] = None,
    angle_span_max: float = 90.0,
) -> Dict[str, float]:
    """
    Sector-based density ratio analysis — extended-radius version.

    The sector now extends to the **image diagonal** rather than only to the
    T-cell → tumour-centroid distance.  This decouples directionality from
    absolute migration distance: a T-cell that has travelled past the tumour
    centroid is still correctly counted inside the forward cone.

    Guard: wells where the tumour subtends > `angle_span_max` degrees (i.e.
    the T-cell cluster is virtually on top of the tumour) return NaN — the
    geometry is degenerate and the density-ratio is uninterpretable.

    Outputs
    -------
    between_count           T-cells inside the directional sector
    between_area_px         pixel area of the sector (after exclusions)
    between_density         between_count / between_area_px
    outside_count           T-cells outside the sector (after exclusions)
    outside_area_px         pixel area outside the sector (after exclusions)
    outside_density         outside_count / outside_area_px
    density_ratio           between_density / outside_density
    left_angle              left tangent angle (deg, relative to T→tumour axis)
    right_angle             right tangent angle (deg)
    angle_span_deg          total angular width of the cone (right − left)
    ref_dist_to_tumor       Euclidean distance from T-cell centroid to tumour centroid
    sector_radius_px        radius used for the sector mask (image diagonal)
    """
    dist = float(np.linalg.norm(tumor_centroid - tcell_centroid))
    ref_vector = tumor_centroid - tcell_centroid
    ref_angle  = float(np.degrees(np.arctan2(ref_vector[0], ref_vector[1])))

    left_angle, right_angle = find_tumor_contact_angles(
        tumor_mask, tcell_centroid, tumor_centroid
    )

    shape = tumor_mask.shape
    # Use the maximum distance from the T-cell centroid to any point on the
    # tumour boundary as the sector radius.  This extends the between-zone to
    # include the entire tumour footprint (near edge → far edge) rather than
    # truncating at the tumour centroid, without inflating the zone into empty
    # territory beyond the tumour (which would dilute between-density).
    tumor_boundary = measure.find_contours(tumor_mask.astype(float), 0.5)
    if tumor_boundary:
        boundary_pts = np.vstack(tumor_boundary)          # (N, 2)
        boundary_dists = np.linalg.norm(
            boundary_pts - tcell_centroid, axis=1
        )
        sector_radius = float(np.max(boundary_dists))     # far edge of tumour
    else:
        # fallback: centroid distance (original behaviour)
        sector_radius = dist

    nan_result = {
        "between_count":     np.nan,
        "between_area_px":   np.nan,
        "between_density":   np.nan,
        "outside_count":     np.nan,
        "outside_area_px":   np.nan,
        "outside_density":   np.nan,
        "density_ratio":     np.nan,
        "left_angle":        np.nan,
        "right_angle":       np.nan,
        "angle_span_deg":    np.nan,
        "ref_dist_to_tumor": dist,
        "sector_radius_px":  sector_radius,
    }

    if left_angle is None or right_angle is None:
        return nan_result

    # Guard: degenerate well (T-cell cluster overlaps tumour → ~360° span)
    angle_span = right_angle - left_angle
    if angle_span > angle_span_max:
        print(f"  [SKIP] angle_span={angle_span:.1f}° > {angle_span_max}° — "
              f"T-cell cluster overlaps tumour; well excluded.")
        return {**nan_result, "angle_span_deg": angle_span}

    # Build shared exclusion: tumour mask + dilated 0h cluster
    exclude = tumor_mask.copy()
    if tcell_mask_0h is not None and tcell_mask_0h.shape == shape:
        exclude = exclude | (tcell_mask_0h > 0)

    # Between sector: A (left tangent → 0°) + B (0° → right tangent)
    # radius = far edge of tumour boundary
    mask_A = create_sector_mask(
        shape, tcell_centroid, left_angle, 0.0,
        radius=sector_radius, exclude_mask=exclude, ref_angle=ref_angle
    )
    mask_B = create_sector_mask(
        shape, tcell_centroid, 0.0, right_angle,
        radius=sector_radius, exclude_mask=exclude, ref_angle=ref_angle
    )
    between_mask = mask_A | mask_B

    # Away disk: restrict D_away to a circle of radius = dist(T-cell centroid → tumor centroid).
    # This excludes cells on the far side of the tumour (beyond the tumour centre) from D_away,
    # because those cells have already migrated past the tumour and should not count as "away".
    h, w = shape
    y, x = np.ogrid[:h, :w]
    away_disk = (
        (y - tcell_centroid[0])**2 + (x - tcell_centroid[1])**2
    ) <= dist**2

    # Outside: non-cone pixels within the away disk, after exclusions
    outside_mask = away_disk & ~between_mask & ~exclude

    # Counts
    between_count = count_tcells_in_mask(watershed_mask, between_mask)
    outside_count = count_tcells_in_mask(watershed_mask, outside_mask)

    # Areas (pixels)
    between_area = int(np.sum(between_mask))
    outside_area = int(np.sum(outside_mask))

    # Densities
    between_density = between_count / between_area if between_area > 0 else 0.0
    outside_density = outside_count / outside_area if outside_area > 0 else 0.0

    # Density ratio
    if outside_density > 0:
        density_ratio = between_density / outside_density
    elif between_density > 0:
        density_ratio = np.inf
    else:
        density_ratio = np.nan

    return {
        "between_count":     between_count,
        "between_area_px":   between_area,
        "between_density":   between_density,
        "outside_count":     outside_count,
        "outside_area_px":   outside_area,
        "outside_density":   outside_density,
        "density_ratio":     density_ratio,
        "left_angle":        left_angle,
        "right_angle":       right_angle,
        "angle_span_deg":    angle_span,
        "ref_dist_to_tumor": dist,
        "sector_radius_px":  sector_radius,
    }


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------

def resolve_mask_path(mask_rel: str, base_dir: Path) -> Optional[Path]:
    """
    Resolve a relative mask path against base_dir, with a fallback to
    base_dir.parent — handles cases where the CSV stores paths that already
    include the experiment-folder prefix (e.g. TPK039 vs TPK077 convention).
    """
    p = base_dir / mask_rel
    if p.exists():
        return p
    p2 = base_dir.parent / mask_rel
    if p2.exists():
        return p2
    return None


def collect_0h_data(
    timepoints: List[Dict], base_dir: Path
) -> Dict[str, Tuple[np.ndarray, Optional[Path]]]:
    """Return {position: (centroid_array, mask_path)} from t=0 timepoint.
    Falls back to the earliest timepoint with a valid T-cell cluster mask
    if t=0 has no T-cell data (e.g. T-cells not imaged at t=0)."""
    data = {}

    # First try strictly t=0
    t0_infos = [tp for tp in timepoints if abs(tp["hours_from_start"]) < 0.1]
    MAX_FRACTION = 0.10   # mask area > 10% of image → likely full-frame artefact

    def _load_valid(info: Dict) -> Dict[str, Tuple[np.ndarray, Optional[Path]]]:
        result = {}
        tp_dir = info["output_subdir"]
        p_masks = tp_dir / "position_masks.csv"
        if not p_masks.exists():
            return result
        df = pd.read_csv(p_masks)
        for _, row in df.iterrows():
            pos = row["position"]
            c_mask_rel = row.get("t_cell_cluster0h_mask_path")
            mask_rel   = (
                c_mask_rel
                if (c_mask_rel and not pd.isna(c_mask_rel))
                else row.get("t_cell_mask") or row.get("t_cell_mask_path")
            )
            if not mask_rel or pd.isna(mask_rel):
                continue
            p = resolve_mask_path(str(mask_rel), base_dir)
            if p is None:
                continue
            mask = tifffile.imread(p) > 0
            # Reject masks that cover most of the image (brightfield artefact)
            if mask.size > 0 and mask.mean() > MAX_FRACTION:
                continue
            cent = compute_centroid(mask)
            if cent is not None:
                result[pos] = (cent, p)
        return result

    for info in t0_infos:
        data.update(_load_valid(info))

    if data:
        print(f"Found {len(data)} reference T-cell entries at 0h.")

    # Supplement: for positions not found at 0h, search earliest subsequent timepoint
    # (handles experiments where some wells lack 0h T-cell masks)
    print("Supplementing with earliest available timepoint for any missing positions …")
    for info in sorted(timepoints, key=lambda x: x["hours_from_start"]):
        if abs(info["hours_from_start"]) < 0.1:
            continue
        candidates = _load_valid(info)
        new_positions = {k: v for k, v in candidates.items() if k not in data}
        if new_positions:
            print(f"  Added {len(new_positions)} positions from t={info['hours_from_start']:.2f}h.")
            data.update(new_positions)
        if candidates:
            break   # only use the single earliest timepoint as supplement

    if not data:
        print("No valid T-cell reference data found in any timepoint.")
    return data


def _detect_base(base_dir: Path, summary_path: Path) -> Path:
    """
    Some experiments store output_subdir as '<experiment_folder>/analysis_output/...'
    (i.e. already include the experiment folder name as a prefix).
    In that case, parse_timepoints must be called with base_dir.parent so paths resolve correctly.
    """
    import csv as _csv
    with open(summary_path, newline="") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            subdir = row.get("output_subdir", "")
            if subdir.startswith(base_dir.name):
                return base_dir.parent
            break
    return base_dir


def analyze(base_dir: Path, analysis_dir: Path, output_csv: Path, config: Dict):
    summary_path = analysis_dir / "run_summary.csv"
    effective_base = _detect_base(base_dir, summary_path)
    timepoints   = parse_timepoints(summary_path, effective_base)

    # Watershed label maps
    watershed_csv = analysis_dir / "tcell_watershed_counts.csv"
    ws_map: Dict = {}
    if watershed_csv.exists():
        df_ws  = pd.read_csv(watershed_csv)
        ws_map = {
            (int(r["time_index"]), r["position"]): r["watershed_mask_path"]
            for _, r in df_ws.iterrows()
        }

    row_t_cell_types = config.get("row_t_cell_types", {})

    # Reference 0h data
    data_0h = collect_0h_data(timepoints, effective_base)
    print(f"Found {len(data_0h)} reference T-cell entries at 0h.")

    records = []
    expanded_mask_cache: Dict[str, np.ndarray] = {}

    for info in timepoints:
        print(f"Analyzing migration (V3) for {info['hours_from_start']:.2f}h ...")
        timepoint_dir = info["output_subdir"]
        pos_masks     = timepoint_dir / "position_masks.csv"
        if not pos_masks.exists():
            continue

        df_masks = pd.read_csv(pos_masks)

        for _, row in df_masks.iterrows():
            pos_name = row["position"]
            row_code = pos_name[:3]

            # Skip wells with no T-cells
            if row_t_cell_types.get(row_code) == "none":
                continue

            tumor_rel = row.get("tumor_mask") or row.get("tumor_mask_path")
            if not tumor_rel or (isinstance(tumor_rel, float) and pd.isna(tumor_rel)):
                continue

            # Need 0h reference
            if pos_name not in data_0h:
                continue
            tcell_cent_0h, mask_0h_path = data_0h[pos_name]

            # Load tumor mask
            tumor_path = resolve_mask_path(str(tumor_rel), effective_base)
            if tumor_path is None:
                continue
            tumor_mask = ensure_mask(tumor_path)

            # Load watershed labels
            ws_path_rel = ws_map.get((info["index"], pos_name))
            if not ws_path_rel:
                continue
            ws_path = resolve_mask_path(str(ws_path_rel), effective_base)
            if ws_path is None:
                continue
            ws_labels = tifffile.imread(ws_path)

            tumor_cent = compute_centroid(tumor_mask)
            if tumor_cent is None:
                continue

            # Dilated 0h exclusion mask (cached)
            if pos_name not in expanded_mask_cache:
                p0h = resolve_mask_path(str(mask_0h_path), base_dir) or mask_0h_path
                mask_0h  = ensure_mask(p0h)
                expanded = binary_dilation(mask_0h, disk(50))
                expanded_mask_cache[pos_name] = expanded
            expanded_0h = expanded_mask_cache[pos_name]

            # Run V3 analysis
            res = analyze_migration_v3(
                tumor_mask     = tumor_mask,
                tcell_centroid = tcell_cent_0h,
                tumor_centroid = tumor_cent,
                watershed_mask = ws_labels,
                tcell_mask_0h  = expanded_0h,
            )

            rec = {
                "time_index": info["index"],
                "hours":      info["hours_from_start"],
                "position":   pos_name,
                "row_group":  row.get("row_group", ""),
                **res,
            }
            records.append(rec)

    if records:
        df = pd.DataFrame(records)
        ensure_dir(analysis_dir)
        out_path = analysis_dir / output_csv
        df.to_csv(out_path, index=False)
        print(f"Saved migration metrics (V3) to {out_path}")
    else:
        print("No records produced — check masks and watershed files.")


def main():
    parser = argparse.ArgumentParser(description="Analyze Migration V3 — Sector Density Ratio")
    parser.add_argument("--config",       type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir",     type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--output-csv",   type=Path, default="tcell_migration_metrics.csv")

    args   = parser.parse_args()
    config = load_config(args.config)
    analyze(
        args.base_dir.resolve(),
        (args.base_dir / args.analysis_dir).resolve(),
        args.output_csv,
        config,
    )


if __name__ == "__main__":
    main()
