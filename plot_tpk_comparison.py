
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

def plot_comparison(output_dir, mini=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = "analysis_output_mini" if mini else "analysis_output"
    # Configuration
    experiments = [
        {
            "label": "Patient #1",
            "path": f"../260123 TPK039 co-culture SH/{suffix}",
            "exclude": ["r06c07"],
            "color": "#457B9D",
            "marker": "s"
        },
        {
            "label": "Patient #3",
            "path": f"../260116 TPK077 co-culture SH/{suffix}",
            "exclude": ['r02c03', 'r02c04', 'r03c04', 'r04c02', 'r05c02', 'r05c03', 'r06c02'],
            "color": "#E63946",
            "marker": "o"
        }
    ]
    
    target_group = "tumor_plus_tils_10_1"
    
    metrics = [
        {"file": "tumor_death_metrics.csv", "col": "death_intensity_mean", "name": "Mean SYTOX Intensity"},
        {"file": "tumor_death_metrics.csv", "col": "death_intensity_sum", "name": "Total SYTOX Intensity"},
        {"file": "tumor_death_metrics.csv", "col": "death_intensity_normalized", "name": "Sytox Fold Change (vs 0h)"},
        # Adding T-cell metrics just in case
        {"file": "tcell_migration_metrics.csv", "col": "delta_migration", "name": "Specific Directionality (Delta)"},
        {"file": "tcell_migration_metrics.csv", "col": "directional_count", "name": "Directional Count"},
        {"file": "tcell_migration_metrics.csv", "col": "sum_migration", "name": "Sum Migration (Dir + Ctrl)"},
        {"file": "tcell_residence_metrics.csv", "col": "inside_fraction", "name": "Infiltration Fraction"},
        {"file": "tcell_residence_metrics.csv", "col": "inside_count", "name": "Inside Count"},
    ]
    
    sns.set_style("whitegrid")
    
    for m in metrics:
        plt.figure(figsize=(8, 6))
        
        has_data = False
        
        for exp in experiments:
            csv_path = Path(exp["path"]) / m["file"]
            if not csv_path.exists():
                print(f"Skipping {exp['label']} for {m['col']} (file not found)")
                continue
                
            df = pd.read_csv(csv_path)
            
            # Filter Group
            if 'row_group' not in df.columns: continue
            df = df[df['row_group'] == target_group]
            
            # Filter Exclusions
            if 'position' in df.columns and exp["exclude"]:
                df = df[~df['position'].isin(exp["exclude"])]
            
            if df.empty:
                print(f"No data for {exp['label']} group {target_group}")
                continue
                
            # Clean Data
            if 'hours' in df.columns:
                df['hours'] = pd.to_numeric(df['hours'])
            
            # Compute 'sum_migration' on the fly if needed
            if m['col'] == 'sum_migration' and 'sum_migration' not in df.columns:
                if 'directional_count' in df.columns and 'control_count' in df.columns:
                     df['sum_migration'] = df['directional_count'] + df['control_count']
                else:
                     print(f"Skipping sum_migration for {exp['label']} (missing columns)")
                     continue

            df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[m['col']])
            
            # Aggregate
            summary = df.groupby('hours')[m['col']].agg(['mean', 'sem']).reset_index()
            
            if summary.empty: continue
            
            has_data = True
            
            plt.plot(
                summary['hours'], 
                summary['mean'], 
                label=exp['label'],
                color=exp['color'],
                marker=exp['marker'],
                linewidth=2,
                alpha=0.8
            )
            
            # Optional: Error bars (User originally didn't like them, but for cross-exp comparison 
            # of MEANs, maybe fine? But user asked to remove them before. I'll omit them for consistency.)
            # plt.fill_between(summary['hours'], summary['mean'] - summary['sem'], summary['mean'] + summary['sem'], color=exp['color'], alpha=0.2)
            
        if has_data:
            plt.title(f"{m['name']} - E:T 10:1 Comparison", fontsize=14)
            plt.xlabel("Time (Hours)", fontsize=12)
            plt.ylabel(m['name'], fontsize=12)
            plt.legend(frameon=False, fontsize=10)
            plt.tight_layout()
            
            out_name = f"compare_10_1_{m['col']}.png"
            out_path = output_dir / out_name
            plt.savefig(out_path, dpi=300)
            plt.close()
            print(f"Saved {out_path}")
        else:
            plt.close()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini", action="store_true",
                    help="Use analysis_output_mini for TPK039 & TPK077")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = args.output_dir or "analysis_output_comparison"
    mini = args.mini
    plot_comparison(out, mini=mini)
