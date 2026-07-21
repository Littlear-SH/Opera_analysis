import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path
import numpy as np
from itertools import cycle

def plot_per_well(analysis_dir, output_dir):
    analysis_dir = Path(analysis_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define files and metrics to process
    targets = [
        {
            "filename": "tumor_death_metrics.csv",
            "metrics": {
                'death_intensity_sum': 'Sytox Total Intensity',
                'tumor_area_px': 'Tumor Mask Area (px)',
                'death_intensity_mean': 'Sytox Mean Intensity'
            }
        },
        {
            "filename": "tcell_migration_metrics.csv",
            "metrics": {
                'delta_migration': 'Specific Directionality (Delta)',
                'directional_count': 'Directional Count',
                'control_count': 'Control Count'
            }
        },
        {
            "filename": "tcell_residence_metrics.csv",
            "metrics": {
                'inside_fraction': 'T-cell Infiltration Fraction',
                'inside_count': 'T-cell Inside Count'
            }
        }
    ]

    for target in targets:
        input_csv = analysis_dir / target["filename"]
        if not input_csv.exists():
            print(f"Skipping {target['filename']}, not found.")
            continue
            
        print(f"Processing {target['filename']}...")
        df = pd.read_csv(input_csv)
        
        # Ensure hours is numeric
        if 'hours' in df.columns:
            df['hours'] = pd.to_numeric(df['hours'])
            
        # Add derived metrics for Migration
        if target["filename"] == "tcell_migration_metrics.csv":
            if 'directional_count' in df.columns and 'control_count' in df.columns:
                df['sum_migration'] = df['directional_count'] + df['control_count']
                target["metrics"]['sum_migration'] = 'Sum Migration (Directional + Control)'
        
        # Get groups and sort
        if 'row_group' not in df.columns:
            print(f"  Missing 'row_group' in {target['filename']}, skipping.")
            continue
            
        groups = sorted(df['row_group'].unique())
        
        # Explicit color mapping requested by user
        fixed_color_map = {
            "only_tumor": "tab:blue",
            "tumor_plus_cisplatin": "tab:orange", 
            "tumor_plus_tils_10_1": "tab:green",
            "tumor_plus_tils_20_1": "tab:purple",
            "tumor_plus_tils_30_1": "tab:red"
        }
        
        # Fallback for unknown groups
        extra_groups = [g for g in groups if g not in fixed_color_map]
        if extra_groups:
            extra_palette = sns.color_palette("husl", n_colors=len(extra_groups))
            for i, g in enumerate(extra_groups):
                fixed_color_map[g] = extra_palette[i]
                
        group_color_map = fixed_color_map
        
        # Assign markers to wells WITHIN each group
        markers_list = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', 'H', '+', 'x', 'd']
        well_marker_map = {}
        
        for group in groups:
            wells_in_group = sorted(df[df['row_group'] == group]['position'].unique())
            marker_cycler = cycle(markers_list)
            for well in wells_in_group:
                well_marker_map[well] = next(marker_cycler)
                
        sns.set_style("whitegrid")
        
        for col, label in target["metrics"].items():
            if col not in df.columns:
                print(f"  Metric {col} not found in CSV, skipping.")
                continue
                
            plt.figure(figsize=(10, 6))
            
            # Plot each well as a line
            positions = sorted(df['position'].unique())
            
            for pos in positions:
                subset = df[df['position'] == pos].sort_values('hours')
                
                # Check if well has data beyond 0h
                max_hours = subset['hours'].max()
                if max_hours < 1.0: 
                    continue
                
                group = subset.iloc[0]['row_group']
                
                # Filter out "only_tumor" and "tumor_plus_cisplatin" for T-cell metrics
                if target["filename"] in ["tcell_migration_metrics.csv", "tcell_residence_metrics.csv"]:
                    if group in ["only_tumor", "tumor_plus_cisplatin"]:
                        continue

                color = group_color_map.get(group, 'gray')
                marker = well_marker_map.get(pos, 'o')
                
                plt.plot(
                    subset['hours'], 
                    subset[col], 
                    marker=marker, 
                    color=color, 
                    label=f"{pos} ({group})",
                    linewidth=1.5,
                    markersize=6,
                    alpha=0.8
                )
                
            plt.title(f"{label} over Time per Well", fontsize=14)
            plt.xlabel("Time (Hours)", fontsize=12)
            plt.ylabel(label, fontsize=12)
            
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0., fontsize=8, ncol=1)
            
            plt.tight_layout()
            outfile = output_dir / f"lineplot_per_well_{col}.png"
            plt.savefig(outfile, dpi=300)
            plt.close()
            print(f"  Saved plot: {outfile}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis_dir", help="Directory containing metrics CSVs")
    parser.add_argument("output_dir", help="Directory to save plots")
    args = parser.parse_args()
    
    plot_per_well(args.analysis_dir, args.output_dir)
