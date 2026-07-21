#!/usr/bin/env python3

"""
Generic Generate Masks Script.
Creates tumor and T-cell binary masks from channel projections.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import exposure, filters, measure, morphology, transform

from utils import load_config, parse_timepoints, split_position

def normalize_image(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32, copy=False)
    lower = np.percentile(img, 2)
    upper = np.percentile(img, 99.7)
    if upper <= lower:
        return np.zeros_like(img)
    img = exposure.rescale_intensity(img, in_range=(lower, upper), out_range=(0.0, 1.0))
    return img

def segment_tumor(image: np.ndarray,
                  thresh_factor: float = 0.78,
                  closing_disk: int = 5,
                  min_size: int = 2000,
                  final_dilation: int = 4,
                  gaussian_sigma: float = 1.2) -> np.ndarray:
    """
    Segment tumour from CellTracker Green channel.

    Parameters (all overridable via config 'tumor_seg_params')
    ----------------------------------------------------------
    thresh_factor   : Otsu multiplier. Lower = more permissive (captures diffuse cells).
                      Default 0.78 (conservative); use ~0.45 for diffuse tumours.
    closing_disk    : Morphological closing radius (px) to merge scattered cells.
                      Default 5; use 20 for diffuse/scattered cell populations.
    min_size        : Minimum connected-component size to keep (px).
    final_dilation  : Final mask dilation radius (px).
    gaussian_sigma  : Pre-smoothing sigma.
    """
    norm = normalize_image(image)
    if not np.any(norm):
        return np.zeros_like(norm, dtype=bool)
    blurred = filters.gaussian(norm, sigma=gaussian_sigma)
    try:
        thresh = filters.threshold_otsu(blurred)
    except ValueError:
        thresh = 0.1
    mask = blurred > (thresh * thresh_factor)
    mask = morphology.binary_closing(mask, morphology.disk(closing_disk))
    mask = ndi.binary_fill_holes(mask)
    mask = morphology.remove_small_objects(mask, min_size=min_size)
    labeled = measure.label(mask)
    if labeled.max() > 0:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        largest = counts.argmax()
        mask = labeled == largest
        mask = morphology.binary_dilation(mask, morphology.disk(final_dilation))
    else:
        mask = np.zeros_like(mask, dtype=bool)
    return mask

def segment_t_cells(
    image: np.ndarray,
    time_hours: float,
    baseline_cluster: Optional[np.ndarray] = None,
    detect_initial_cluster: bool = False,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    norm = normalize_image(image)
    if not np.any(norm):
        return np.zeros_like(norm, dtype=bool), None
    blurred = filters.gaussian(norm, sigma=1.2)
    try:
        thresh = filters.threshold_otsu(blurred)
    except ValueError:
        thresh = 0.1
    dog = blurred - filters.gaussian(norm, sigma=5.0)
    dog = np.clip(dog, 0, None)
    dog = normalize_image(dog)
    initial_mask = blurred > max(thresh * 0.6, 0.08)
    initial_mask = morphology.binary_closing(initial_mask, morphology.disk(2))
    initial_mask = ndi.binary_fill_holes(initial_mask)

    if detect_initial_cluster:
        labeled = measure.label(initial_mask)
        if labeled.max() > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = counts.argmax()
            cluster_mask = labeled == largest
            cluster_mask = morphology.binary_dilation(cluster_mask, morphology.disk(3))
            return cluster_mask, cluster_mask
        return np.zeros_like(initial_mask, dtype=bool), np.zeros_like(initial_mask, dtype=bool)

    if baseline_cluster is not None and baseline_cluster.shape != dog.shape:
        # Resize/crop logic same as original
        if (
            baseline_cluster.ndim == 2
            and baseline_cluster.shape[1] == dog.shape[1]
            and abs(baseline_cluster.shape[0] - dog.shape[0]) <= 16
        ):
            adjusted = np.zeros_like(dog, dtype=bool)
            rows = min(baseline_cluster.shape[0], dog.shape[0])
            adjusted[:rows, :] = baseline_cluster[:rows, :]
            baseline_cluster = adjusted

    high = np.percentile(dog, 98.5)
    base = np.percentile(dog, 80)
    if high <= 0:
        high = 1.0
    if base >= high:
        base = high * 0.6
    time_alpha = float(np.clip(time_hours / 48.0, 0.0, 1.0))
    mix = 0.18 + 0.18 * time_alpha
    threshold = base + (high - base) * mix
    threshold = max(threshold, 0.15)
    refined = dog > threshold
    refined = morphology.remove_small_objects(refined, min_size=40)
    refined = morphology.binary_opening(refined, morphology.disk(1))
    refined = morphology.binary_closing(refined, morphology.disk(2))
    refined = ndi.binary_fill_holes(refined)
    if baseline_cluster is not None:
        if refined.shape != baseline_cluster.shape:
            # Resize baseline cluster to match current frame
            # Use order=0 (nearest) to keep it binary
            from skimage.transform import resize
            baseline_cluster = resize(baseline_cluster, refined.shape, order=0, preserve_range=True, anti_aliasing=False).astype(bool)
        else:
            baseline_cluster = baseline_cluster.astype(bool)
            
        refined = refined & (~baseline_cluster)
    refined = morphology.binary_dilation(refined, morphology.disk(2))
    refined = morphology.remove_small_objects(refined, min_size=60)
    return refined, None

def main():
    parser = argparse.ArgumentParser(description="Generate Masks Generic")
    parser.add_argument("--config", type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-file", type=Path, default=None)
    
    args = parser.parse_args()
    config = load_config(args.config)

    # Optional tumor segmentation overrides from config
    _seg = config.get("tumor_seg_params", {})
    tumor_seg_kwargs = {
        "thresh_factor":  _seg.get("thresh_factor",  0.78),
        "closing_disk":   _seg.get("closing_disk",   5),
        "min_size":       _seg.get("min_size",        2000),
        "final_dilation": _seg.get("final_dilation",  4),
        "gaussian_sigma": _seg.get("gaussian_sigma",  1.2),
    }
    print(f"Tumor seg params: {tumor_seg_kwargs}")

    base_dir = args.base_dir.resolve()
    analysis_dir = (base_dir / args.analysis_dir).resolve()
    
    summary_path = args.summary_file if args.summary_file else analysis_dir / "run_summary.csv"
    
    # Load settings from config
    # Fallback group logic: which group uses fallback mask from another well?
    # e.g. "only_t_cell" uses mask from "r04"
    fallback_rules = config.get("fallback_rules", {}) 
    # Example: {"only_t_cell": {"source_row": "r04", "suffix": "tumor_mask"}}
    
    timepoints = parse_timepoints(summary_path, base_dir)
    cluster_masks = {}

    for info in timepoints:
        print(f"Generating masks for timepoint {info['index']} ({info['hours_from_start']}h)...")
        timepoint_dir = info['output_subdir']
        position_csv = timepoint_dir / "position_outputs.csv"
        
        if not position_csv.exists():
            continue
            
        position_rows = []
        with position_csv.open("r", newline="") as f:
            reader = csv.DictReader(f)
            position_rows = list(reader)
            
        if not position_rows: continue
        
        position_summary_masks = []
        
        # Determine available files
        for prow in position_rows:
            pos_name = prow["position"]
            row_code, _ = split_position(pos_name)
            
            # Use config to check if we should process this row
            # If not in position_selection, might skip? But process_opera_generic already filtered.
            
            position_dir = timepoint_dir / pos_name
            masks_dir = position_dir / "masks"
            masks_dir.mkdir(parents=True, exist_ok=True)
            
            # Paths from JSON in CSV (we stored as JSON in the generic script? Or CSV columns?)
            # The generic script stored: position, row_data... 
            # Actually generic script stored a JSON dump in column 1? No, we need to check process_opera_generic output format.
            # In process_opera_generic.py, we output: [pos, row_group... cell_death_path...] OR [pos, json_dump]?
            # CHECK process_opera_generic.py output format:
            # It outputs: [name, json_dumps(found_files)]
            # So the CSV header is absent or different. 
            # WAIT, process_opera_generic.py output logic was:
            # row_data = [position_dir.name]
            # row_data.append(json.dumps(found_files))
            # No header written in process_opera_generic main loop for position_rows? 
            # I must fix process_opera_generic.py to write a consistent CSV format first!
            
            # Assuming we fix that, let's assume we can get file paths.
            # For now, let's rely on finding files in the folder structure since it is standardized (generic).
            # standard: position_dir / f"{pos_name}_{label}_max.tiff"
            
            # Determine row group with well-level override
            well_groups = config.get("well_groups", {})
            if pos_name in well_groups:
                row_group = well_groups[pos_name]
            else:
                # Fallback to row-level or existing (if process_opera put it there)
                # But safer to re-read from config to handle config updates
                row_group = config.get("row_groups", {}).get(row_code, "unknown")

            # Resolve paths
            tumor_path = list(position_dir.glob("*_tumor_max.tiff"))
            tumor_path = tumor_path[0] if tumor_path else None

            # Config-aware T-cell path: check if t_cells channel exists for this timepoint
            is_0h = abs(info['hours_from_start']) < 0.1
            ch_labels_key = "channel_labels_0h" if is_0h else "channel_labels"
            ch_labels = config.get(ch_labels_key, config.get("channel_labels", {}))
            has_tcells_channel = "t_cells" in ch_labels.values()
            if has_tcells_channel:
                t_cell_path = list(position_dir.glob("*_t_cells_max.tiff"))
                t_cell_path = t_cell_path[0] if t_cell_path else None
            else:
                t_cell_path = None  # No T-cell channel at this timepoint (e.g. TPK072 0h)
            
            tumor_mask = None
            tumor_mask_path = masks_dir / f"{pos_name}_tumor_mask.tiff"
            
            # Fallback logic
            fallback_rule = fallback_rules.get(row_group)
            if fallback_rule:
                # e.g. use r04 mask
                source_row = fallback_rule.get("source_row")
                # Construct source position name: e.g. r04c03
                # Assume same column index
                col_part = pos_name[3:]
                fallback_pos = f"{source_row}{col_part}"
                fallback_file = timepoint_dir / fallback_pos / "masks" / f"{fallback_pos}_tumor_mask.tiff"
                
                if fallback_file.exists():
                     tumor_mask = tifffile.imread(fallback_file) > 0
                else:
                    # Try to segment from image if fallback fails?
                    pass
            else:
                 if tumor_path:
                      tumor_mask = segment_tumor(tifffile.imread(tumor_path),
                                                 **tumor_seg_kwargs)
            
            if tumor_mask is not None:
                if args.overwrite or not tumor_mask_path.exists():
                    tifffile.imwrite(tumor_mask_path, (tumor_mask.astype(np.uint8)*255), compression="zlib")
            
            # T-cell mask
            t_cell_mask_path = masks_dir / f"{pos_name}_tcell_mask.tiff"
            cluster_mask = None
            cluster_mask_path = None
            
            if t_cell_path:
                 t_cell_img = tifffile.imread(t_cell_path)
                 baseline_cluster = cluster_masks.get(pos_name)
                 
                 tc_mask, cl_mask = segment_t_cells(
                     t_cell_img, 
                     time_hours=info['hours_from_start'],
                     baseline_cluster=baseline_cluster,
                     detect_initial_cluster=(info['index'] == 1)
                 )
                 
                 if args.overwrite or not t_cell_mask_path.exists():
                      tifffile.imwrite(t_cell_mask_path, (tc_mask.astype(np.uint8)*255), compression="zlib")
                 
                 if info['index'] == 1 and cl_mask is not None:
                      cluster_mask_path = masks_dir / f"{pos_name}_tcell_cluster0h_mask.tiff"
                      tifffile.imwrite(cluster_mask_path, (cl_mask.astype(np.uint8)*255), compression="zlib")
                      cluster_masks[pos_name] = cl_mask.astype(bool)
            
            # Add to summary (simplistic)
            position_summary_masks.append({
                "position": pos_name,
                "tumor_mask": str(tumor_mask_path.relative_to(base_dir)) if tumor_mask is not None else "",
                "t_cell_mask": str(t_cell_mask_path.relative_to(base_dir)) if t_cell_path else "",
                "t_cell_cluster0h_mask_path": str(cluster_mask_path.relative_to(base_dir)) if cluster_mask_path else "",
                "row_group": row_group
            })
            
        if args.overwrite or not (timepoint_dir / "position_masks.csv").exists():
             import pandas as pd
             pd.DataFrame(position_summary_masks).to_csv(timepoint_dir / "position_masks.csv", index=False)

if __name__ == "__main__":
    main()
