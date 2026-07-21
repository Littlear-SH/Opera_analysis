#!/usr/bin/env python3

"""
Generate Verification Plots for TPK co-culture Analysis.
Creates visual overlays for Masks, Tumor Death, and T-cell Residence/Migration.
Samples 1 position per group at key timepoints.
"""

import argparse
import csv
from pathlib import Path
import json
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import pandas as pd
from skimage import measure, morphology
from skimage.color import label2rgb
from utils import load_config, parse_timepoints, ensure_dir

def load_image(path):
    if path is None: return None
    if not path.exists(): return None
    img = tifffile.imread(path)
    if img.ndim == 3: img = np.max(img, axis=0)
    return img

def normalize_u16(img):
    if img is None: return None
    # Simple normalization for display
    # Clip to 99th percentile to remove hot pixels
    p99 = np.percentile(img, 99.5)
    if p99 == 0: p99 = 1
    norm = img.astype(float) / p99
    return np.clip(norm, 0, 1)

def get_channel_path(timepoint_dir, pos, channel_label):
    # Standard format: [pos]_[label]_max.tiff inside [pos] dir
    # Or generically found in position_outputs.csv
    # We'll assume standard naming from process_opera_generic
    fname = f"{pos}_{channel_label}_max.tiff"
    return timepoint_dir / pos / fname

def get_mask_path(timepoint_dir, pos, mask_type):
    # Check position_masks.csv first
    p_masks = timepoint_dir / "position_masks.csv"
    if p_masks.exists():
        df = pd.read_csv(p_masks)
        row = df[df["position"] == pos]
        if not row.empty:
            # mask types: tumor_mask, tcell_mask
            col = f"{mask_type}_mask_path"
            if mask_type == "tumor": col = "tumor_mask"
            if mask_type == "tcell": col = "t_cell_mask"
            if mask_type == "watershed": col = "watershed_mask_path" # Not in pos masks usually
            
            # Helper for explicit path columns if they differ
            if mask_type == "tumor" and "tumor_mask" in row.columns:
                return row.iloc[0]["tumor_mask"]
            if mask_type == "tcell" and "t_cell_mask" in row.columns:
                return row.iloc[0]["t_cell_mask"]
            
    # Fallback to standard location
    # [pos]/masks/[pos]_[type]_mask.tiff
    return Path(f"{timepoint_dir.name}/{pos}/masks/{pos}_{mask_type}_mask.tiff")


def generate_plots(base_dir, analysis_dir, config, timepoints_hours=[0, 24, 48]):
    summary_path = analysis_dir / "run_summary.csv"
    stats_timepoints = parse_timepoints(summary_path, base_dir)
    
    if config.get("all_timepoints", False):
        selected_timepoints = stats_timepoints
    else:
        # 1. Select Timepoints (closest to target hours)
        selected_timepoints = []
        for h in timepoints_hours:
            if not stats_timepoints: break
            closest = min(stats_timepoints, key=lambda x: abs(x['hours_from_start'] - h))
            # Avoid duplicates
            if closest not in selected_timepoints:
                selected_timepoints.append(closest)

    print(f"Selected timepoints for verification: {[t['hours_from_start'] for t in selected_timepoints]}")
    
    # OUTPUT DIR
    viz_dir = analysis_dir / "verification_plots"
    ensure_dir(viz_dir)

    channel_map = config.get("channel_labels", {})
    # Identify channels
    ch_bf = None
    ch_result_tumor = None
    ch_result_death = None
    ch_result_tcell = None
    
    for k, v in channel_map.items():
        if "brightfield" in v.lower(): ch_bf = v
        if "tumor" in v.lower(): ch_result_tumor = v
        if "death" in v.lower() or "sytox" in v.lower(): ch_result_death = v
        if "t_cell" in v.lower() or "tcell" in v.lower(): ch_result_tcell = v
        
    print(f"Channel Mapping: BF={ch_bf}, Tumor={ch_result_tumor}, Death={ch_result_death}, T-cell={ch_result_tcell}")

    for info in selected_timepoints:
        tp_dir = info['output_subdir']
        tp_masks_csv = tp_dir / "position_masks.csv"
        
        if not tp_masks_csv.exists(): 
            print(f"Skipping {info['hours_from_start']}h - no masks csv")
            continue
            
        df = pd.read_csv(tp_masks_csv)
        hours = info['hours_from_start']
        
        if config.get("all_images", False):
            # Process ALL positions in the dataframe
            positions_to_process = df["position"].unique()
            print(f"  Generating plots for {len(positions_to_process)} images at {hours:.1f}h...")
        else:
            # Group by row_group and pick distinct positions (e.g., set of unique conditions)
            # Sample 1 per group
            groups = df["row_group"].unique()
            positions_to_process = []
            for group in groups:
                 # Pick first position
                 sample_row = df[df["row_group"] == group].iloc[0]
                 positions_to_process.append(sample_row["position"])
            
        for pos in positions_to_process:
            # Get row for this position
            sample_row = df[df["position"] == pos].iloc[0]
            group = sample_row["row_group"]
            
            # print(f"  Verifying {pos} (Group: {group}) at {hours:.1f}h...")

            # --- LOAD DATA ---
            # Images
            bf_path = get_channel_path(tp_dir, pos, ch_bf)
            # Try enhanced first
            enhanced_name = bf_path.name.replace("_max.tiff", "_enhanced.tiff")
            if (tp_dir / pos / enhanced_name).exists():
                bf_path = tp_dir / pos / enhanced_name
                
            tumor_ch_path = get_channel_path(tp_dir, pos, ch_result_tumor)
            death_ch_path = get_channel_path(tp_dir, pos, ch_result_death)
            tcell_ch_path = get_channel_path(tp_dir, pos, ch_result_tcell)
            
            img_bf = load_image(bf_path)
            img_tumor = load_image(tumor_ch_path)
            img_death = load_image(death_ch_path)
            img_tcell = load_image(tcell_ch_path)
            
            # Masks
            tumor_mask_rel = sample_row.get("tumor_mask")
            if not tumor_mask_rel or pd.isna(tumor_mask_rel): continue
            tumor_mask_path = base_dir / tumor_mask_rel
            
            img_tumor_mask = load_image(tumor_mask_path)
            img_tumor_mask = (img_tumor_mask > 0) if img_tumor_mask is not None else None
            
            # T-cell Mask (Watershed preferably for dots, but mask is ok)
            # Use get_mask_path correctly now
            tcell_mask_rel = get_mask_path(tp_dir, pos, "tcell")
            # If get_mask_path returns specific path string from CSV:
            if isinstance(tcell_mask_rel, str):
                tcell_mask_path = base_dir / tcell_mask_rel
            else:
                 # It might return a Path object if fallback was triggered in get_mask_path, or None?
                 # get_mask_path returns string from CSV or Path object fallback.
                 if isinstance(tcell_mask_rel, Path):
                     tcell_mask_path = tcell_mask_rel
                 else:
                     tcell_mask_path = None
            
            img_tcell_mask = load_image(tcell_mask_path)
            img_tcell_mask = (img_tcell_mask > 0) if img_tcell_mask is not None else None

            # --- PLOT 1: MASK CHECK (BF + Tumor Contour + T-cell Points) ---
            if img_bf is not None and img_tumor_mask is not None:
                plt.figure(figsize=(10, 10))
                plt.imshow(normalize_u16(img_bf), cmap='gray')
                
                # Tumor Contour
                plt.contour(img_tumor_mask, colors='red', linewidths=0.5, alpha=0.7)
                
                # T-cell Centroids
                if img_tcell_mask is not None:
                    try:
                        lbl = measure.label(img_tcell_mask)
                        props = measure.regionprops(lbl)
                        coords = [p.centroid for p in props] # r, c
                        if coords:
                            ys, xs = zip(*coords)
                            plt.scatter(xs, ys, s=2, c='cyan', alpha=0.6, label='T-cells')
                    except Exception as e:
                        print(f"Error plotting t-cells: {e}")
                
                plt.title(f"Mask Check: {pos} ({group}) @ {hours:.1f}h\nRed=Tumor Contour, Cyan=T-cells")
                plt.axis('off')
                outfile = viz_dir / f"verify_masks_{int(hours)}h_{group}_{pos}.png"
                plt.savefig(outfile, dpi=150, bbox_inches='tight')
                plt.close()

            # --- PLOT 2: DEATH CHECK (Death Ch + Tumor Mask) ---
            if img_death is not None and img_tumor_mask is not None:
                plt.figure(figsize=(10, 10))
                # Show Death Channel
                plt.imshow(normalize_u16(img_death), cmap='inferno')
                
                # Show Tumor Mask Interaction
                plt.contour(img_tumor_mask, colors='white', linewidths=0.5, alpha=0.5)
                
                plt.title(f"Death Check: {pos} ({group}) @ {hours:.1f}h\nBg=SYTOX, White=Tumor Mask")
                plt.axis('off')
                outfile = viz_dir / f"verify_death_{int(hours)}h_{group}_{pos}.png"
                # Add text for mean intensity
                if img_tumor_mask.sum() > 0:
                     mean_val = img_death[img_tumor_mask].mean()
                     plt.text(10, 50, f"Mean Sytox Inside: {mean_val:.1f}", color='white', fontsize=12)

                plt.savefig(outfile, dpi=150, bbox_inches='tight')
                plt.close()
            
            # --- PLOT 3: RESIDENCE CHECK (Tumor Outlines + T-cell Inside/Outside) ---
            if img_tumor_mask is not None and img_tcell_mask is not None:
                plt.figure(figsize=(10, 10))
                # Background: Tumor Channel faint or Gray
                if img_tumor is not None:
                    plt.imshow(normalize_u16(img_tumor), cmap='gray', alpha=0.5)
                else:
                    plt.imshow(np.zeros_like(img_tumor_mask), cmap='gray')
                
                plt.contour(img_tumor_mask, colors='white', linewidths=0.5)
                
                # Classify T-cells
                lbl = measure.label(img_tcell_mask)
                props = measure.regionprops(lbl)
                inside_xs, inside_ys = [], []
                outside_xs, outside_ys = [], []
                
                for p in props:
                    r, c = int(p.centroid[0]), int(p.centroid[1])
                    if r < img_tumor_mask.shape[0] and c < img_tumor_mask.shape[1]:
                        if img_tumor_mask[r, c]:
                            inside_ys.append(r)
                            inside_xs.append(c)
                        else:
                            outside_ys.append(r)
                            outside_xs.append(c)
                
                if inside_xs:
                    plt.scatter(inside_xs, inside_ys, c='red', s=5, label='Inside')
                if outside_xs:
                    plt.scatter(outside_xs, outside_ys, c='blue', s=5, label='Outside')
                    
                plt.legend(loc='upper right')
                plt.title(f"Residence Check: {pos} ({group}) @ {hours:.1f}h\nRed=Inside, Blue=Outside")
                plt.axis('off')
                outfile = viz_dir / f"verify_residence_{int(hours)}h_{group}_{pos}.png"
                plt.savefig(outfile, dpi=150, bbox_inches='tight')
                plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--hours", nargs="+", type=int, default=[0, 24, 48], help="Hours to sample")
    parser.add_argument("--all-images", action="store_true", help="Generate plots for ALL images instead of sampling")
    parser.add_argument("--all-timepoints", action="store_true", help="Generate plots for ALL timepoints")
    
    args = parser.parse_args()
    config = load_config(args.config)
    if args.all_images:
        config["all_images"] = True
    if args.all_timepoints:
        config["all_timepoints"] = True
    
    generate_plots(
        args.base_dir.resolve(), 
        (args.base_dir / args.analysis_dir).resolve(), 
        config,
        timepoints_hours=args.hours
    )

if __name__ == "__main__":
    main()
