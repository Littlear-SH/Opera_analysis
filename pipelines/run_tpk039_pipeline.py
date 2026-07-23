#!/usr/bin/env python3

"""
TPK039 Specific Pipeline Runner.
"""
import subprocess
import argparse
from pathlib import Path
import sys

def _resolve(script_name):
    """Locate a step script under engine/ or plots/generic/ after the reorg."""
    root = Path(__file__).resolve().parent.parent
    for sub in ("engine", "plots/generic", "plots/shared"):
        cand = root / sub / script_name
        if cand.exists():
            return str(cand)
    return script_name  # fall back to bare name

def run_step(script_name, args):
    print(f"\n[PIPELINE] Running {script_name}...")
    cmd = [sys.executable, _resolve(script_name)] + args
    ret = subprocess.call(cmd)
    if ret != 0:
        print(f"Error running {script_name}")
        sys.exit(ret)

def main():
    parser = argparse.ArgumentParser(description="Run TPK039 Opera Pipeline")
    parser.add_argument("--base-dir", type=str, default="..")
    # TPK039 specific default
    parser.add_argument("--hs-subdir", type=str, default="260123 TPK039 co-culture SH/hs")
    parser.add_argument("--config", type=str, default="config_tpk039.json")
    parser.add_argument("--analysis-dir", type=str, default="260123 TPK039 co-culture SH/analysis_output")
    parser.add_argument("--demo", action="store_true", help="Run in demo mode (fast, subsets)")
    
    args = parser.parse_args()
    
    # 1. Image Processing
    proc_args = [
        "--base-dir", args.base_dir,
        "--hs-subdir", args.hs_subdir,
        "--config", args.config,
        "--output-dir", args.analysis_dir,
        "--summary"
    ]
    if args.demo:
        proc_args.append("--demo")
        
    run_step("process_opera_generic.py", proc_args)
    
    # 2. Mask Generation
    run_step("generate_masks_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir,
        "--overwrite"
    ])
    
    # 3. Watershed
    run_step("watershed_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir
    ])

    # 4. Analysis - Death
    run_step("analyze_tumor_death_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir,
        "--output-csv", "tumor_death_metrics.csv"
    ])

    # 5. Analysis - Residence
    run_step("analyze_tcell_residence_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir
    ])

    # 6. Analysis - Migration
    run_step("analyze_tcell_migration_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir
    ])
    
    # 7. Plotting (Timecourse)
    run_step("plot_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir
    ])
    
    # 8. Comparison Plotting
    run_step("plot_comparison_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir,
        "--figures-dir", "figures_comparisons"
    ])
    
    print("\n[PIPELINE] TPK039 Pipeline completed successfully.")

if __name__ == "__main__":
    main()
