#!/usr/bin/env python3

"""
Generic Watershed Split Script.
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import tifffile
import pandas as pd
from scipy import ndimage as ndi
from skimage import feature, morphology, segmentation
import matplotlib.pyplot as plt

from utils import load_config, parse_timepoints, split_position, ensure_dir

def watershed_split(mask, min_size, min_distance):
    if min_size > 0:
        mask = morphology.remove_small_objects(mask.astype(bool), min_size=min_size)
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros_like(mask, dtype=np.int32)

    distance = ndi.distance_transform_edt(mask)
    local_max = feature.peak_local_max(
        distance,
        labels=mask,
        min_distance=min_distance,
        footprint=np.ones((min_distance * 2 + 1, min_distance * 2 + 1)),
    )
    markers = np.zeros_like(distance, dtype=bool)
    if local_max.size > 0:
        markers[tuple(local_max.T)] = True
    markers_labeled, _ = ndi.label(markers)

    if markers_labeled.max() == 0:
        markers_labeled, _ = ndi.label(mask)
        return markers_labeled.astype(np.int32)

    labels = segmentation.watershed(-distance, markers_labeled, mask=mask)
    return labels.astype(np.int32)

def main():
    parser = argparse.ArgumentParser(description="Watershed Generic")
    parser.add_argument("--config", type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--output-csv", type=Path, default=Path("tcell_watershed_counts.csv"))
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    base_dir = args.base_dir.resolve()
    analysis_dir = (base_dir / args.analysis_dir).resolve()
    summary_path = analysis_dir / "run_summary.csv"
    timepoints = parse_timepoints(summary_path, base_dir)
    
    records = []
    
    for info in timepoints:
        print(f"Watershed splitting for timepoint {info['index']}...")
        timepoint_dir = info['output_subdir']
        mask_csv = timepoint_dir / "position_masks.csv"
        
        if not mask_csv.exists():
            continue
        
        df_masks = pd.read_csv(mask_csv)
        
        for _, row in df_masks.iterrows():
            pos_name = row["position"]
            if pd.isna(row["t_cell_mask"]) or not row["t_cell_mask"]:
                continue
                
            mask_path = base_dir / row["t_cell_mask"]
            if not mask_path.exists():
                continue
                
            mask = tifffile.imread(mask_path) > 0
            labels = watershed_split(mask, min_size=20, min_distance=5)
            
            # Save watershed mask
            out_dir = analysis_dir / "watershed_masks" / f"{info['index']:02d}_{pos_name}"
            ensure_dir(out_dir)
            out_path = out_dir / "watershed_tcell_mask.tiff"
            tifffile.imwrite(out_path, labels)
            
            records.append({
                "time_index": info['index'],
                "hours": info['hours_from_start'],
                "position": pos_name,
                "watershed_mask_path": str(out_path.relative_to(base_dir)),
                "cell_count": int(labels.max())
            })
            
    if records:
        df = pd.DataFrame(records)
        ensure_dir(analysis_dir)
        df.to_csv(analysis_dir / args.output_csv, index=False)

if __name__ == "__main__":
    main()
