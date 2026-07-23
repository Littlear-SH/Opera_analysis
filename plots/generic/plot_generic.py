#!/usr/bin/env python3

"""
Generic Plotting Script.
Reads metrics CSVs and generates timecourse plots.
Supports new metrics from V2 analysis.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent / 'engine'))  # utils
from utils import load_config, ensure_dir

def format_label(s):
    if "10_1" in s: return "E:T=10:1"
    if "20_1" in s: return "E:T=20:1"
    if "30_1" in s: return "E:T=30:1"
    if "cisplatin" in s: return "+cisplatin"
    if "only_tumor" in s: return "Tumor Only"
    return s

def plot_metric(df, metric_col, group_col, time_col, output_path, title, target={}, ylabel=None):
    plt.figure(figsize=(6, 4))
    
    # Calculate means (no errors needed for plot, but aggregation is fine)
    summary = df.groupby([group_col, time_col])[metric_col].agg(['mean']).reset_index()
    
    groups = summary[group_col].unique()
    # Sort groups if possible to match 10, 20, 30 order
    # Simple sort might work: 10, 20, 30.
    
    # Custom sort for E:T
    def sort_key(g):
        if "10_1" in g: return 10
        if "20_1" in g: return 20
        if "30_1" in g: return 30
        if "only_tumor" in g: return 0
        return 100
        
    sorted_groups = sorted(groups, key=sort_key)

    is_tcell_plot = "tcell" in target.get("filename", "")

    # Fixed Color Mapping
    color_map = {
        "only_tumor": "tab:blue",
        "tumor_plus_cisplatin": "tab:orange", 
        "tumor_plus_tils_10_1": "tab:green",
        "tumor_plus_tils_20_1": "tab:purple",
        "tumor_plus_tils_30_1": "tab:red"
    }

    for group in sorted_groups:
        if "missing" in group: continue
        
        # Exclude cisplatin from T-cell plots as requested
        if is_tcell_plot and "cisplatin" in group: continue
        
        subset = summary[summary[group_col] == group]
        if subset.empty: continue
        
        label_text = format_label(group)
        print(f"    Plotting group {group} as '{label_text}' with {len(subset)} points. Mean start: {subset.iloc[0]['mean']:.2f}, end: {subset.iloc[-1]['mean']:.2f}")
        
        # Get color
        color = color_map.get(group, None) 
        # If unknown, let matplotlib cycle or specific default? 
        # Better to let it align if not in map, but we want uniformity.
        # Fallback to current cycle if None? 
        # Simple hack: Use 'gray' or let matplotlib default if None, but try map first.
        
        plt.plot(
            subset[time_col], 
            subset['mean'], 
            marker='o', 
            label=label_text,
            color=color, # Explicit color
            alpha=0.8,
            linewidth=2
        )
        
    plt.title(title)
    plt.xlabel("Time (Hours)")
    plt.ylabel(ylabel if ylabel else metric_col)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=False)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Plot Generic Metrics")
    parser.add_argument("--config", type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--figures-dir", type=Path, default="figures_generic")
    parser.add_argument("--exclude-wells", nargs="+", help="List of wells to exclude (e.g. r06c07 r02c03)")
    parser.add_argument("--output-suffix", type=str, default="", help="Suffix for output files (e.g. _filtered)")
    parser.add_argument("--max-hours", type=float, default=72.0, help="Maximum hours to include (default: 72.0)")
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    base_dir = args.base_dir.resolve()
    analysis_dir = (base_dir / args.analysis_dir).resolve()
    figures_dir = analysis_dir / args.figures_dir
    ensure_dir(figures_dir)
    
    targets = [
        {
            "filename": "tumor_death_metrics.csv",
            "metrics": [
                ("death_intensity_mean", "Mean SYTOX Intensity"), 
                ("death_intensity_sum", "Total SYTOX Intensity"),
                ("death_intensity_normalized", "Fold Change (vs 0h)"),
                ("death_rate_per_hour", "Death Rate (a.u./h)")
            ],
            "group_by": "row_group" 
        },
        {
            "filename": "tcell_residence_metrics.csv",
            "metrics": [
                ("inside_fraction", "T-cell Infiltration Fraction"),
                ("inside_fraction", "T-cell Infiltration Fraction"),
                ("inside_count", "Inside Count"),
                ("inside_density", "Inside Density (Cells/px)")
            ],
            "group_by": "row_group"
        },
        {
            "filename": "tcell_migration_metrics.csv",
            "metrics": [
                ("delta_migration", "Specific Directionality (Delta)"),
                ("directional_count", "Directional Count"),
                ("control_count", "Control Count"),
                ("delta_migration_v2", "Specific Directionality (Delta V2)"),
                ("control_count_v2", "Control Count (Double Only)")
            ],
            "group_by": "row_group"
        }
    ]
    
    for target in targets:
        csv_path = analysis_dir / target["filename"]
        if not csv_path.exists():
            continue
            
        print(f"Plotting metrics for {target['filename']}...")
        df = pd.read_csv(csv_path)
        
        # Replace infinite values used in ratio calc
        df = df.replace([np.inf, -np.inf], np.nan)

        # Standard Filtering: Even hours only, <= 72h
        if "hours" in df.columns:
            # Keep approximately even hours (allow small float deviation)
            # 0, 2, 4 ... -> x % 2 < 0.1 or > 1.9
            # Better: round to nearest int, check % 2
            df["hours_rounded"] = df["hours"].round().astype(int)
            original_count = len(df)
            
            # Filter: Even hours AND <= max_hours
            limit_hours = args.max_hours if args.max_hours is not None else 72.0
            df = df[
                (df["hours_rounded"] % 2 == 0) & 
                (df["hours"] <= limit_hours)
            ]
            
            filtered_count = len(df)
            if original_count > filtered_count:
                print(f"  Applied Standard Filter (Even hours, <={limit_hours}h): Dropped {original_count - filtered_count} rows.")
        
        # Filter Outliers
        if args.exclude_wells:
            # Assuming 'position' column exists in metrics files, which it usually does for per-well analysis
            # But these are aggregated files. Wait, metrics files are typically per-well granularity (or per-image).
            # Yes, standard metrics files from this pipeline have 'position'.
            if 'position' in df.columns:
                print(f"  Filtering out wells: {args.exclude_wells}")
                original_len = len(df)
                df = df[~df['position'].isin(args.exclude_wells)]
                print(f"  Removed {original_len - len(df)} rows.")
        
        group_col = target["group_by"]
        if group_col not in df.columns:
            print(f"  [WARN] Missing group column '{group_col}', skipping.")
            continue
            
        for metric_info in target["metrics"]:
            if isinstance(metric_info, tuple):
                metric, label = metric_info
            else:
                metric, label = metric_info, metric_info
                
            if metric not in df.columns: continue
            
            # Filter NaNs for plotting
            plot_df = df.dropna(subset=[metric])
            if plot_df.empty: continue
            
            # Print debug info for this metric
            print(f"  [DEBUG] Data for {metric}:")
            debug_summary = plot_df.groupby([group_col])[metric].agg(['count', 'mean', 'min', 'max'])
            print(debug_summary)

            out_name = f"plot_{target['filename'].replace('.csv','')}_{metric}{args.output_suffix}.png"
            title = f"{label} over Time"
            
            plot_metric(
                plot_df, 
                metric, 
                group_col, 
                "hours", 
                figures_dir / out_name, 
                title,
                target=target, # Pass target info for filtering
                ylabel=label
            )
            print(f"  -> Saved {out_name}")

if __name__ == "__main__":
    import numpy as np # Implicit dependency for inf replacement
    main()
