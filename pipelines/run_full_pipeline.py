#!/usr/bin/env python3

"""
Full Run Pipeline.
Orchestrates:
1. process_opera_generic.py (Images)
2. generate_masks_generic.py (Masks)
3. watershed_generic.py (Split)
4. Analysis scripts (Death, Residence, Migration)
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
    parser = argparse.ArgumentParser(description="Run Full Opera Pipeline")
    parser.add_argument("--base-dir", type=str, default=".")
    parser.add_argument("--hs-subdir", type=str, default="rawdata")
    parser.add_argument("--config", type=str, default="experiment_config.json")
    parser.add_argument("--analysis-dir", type=str, default="analysis_output_generic")
    
    # Pass through args
    args = parser.parse_args()
    
    # 1. Image Processing
    run_step("process_opera_generic.py", [
        "--base-dir", args.base_dir,
        "--hs-subdir", args.hs_subdir,
        "--config", args.config,
        "--output-dir", args.analysis_dir,
        "--summary"
    ])
    
    # 2. Mask Generation
    run_step("generate_masks_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir,
        "--overwrite" # default to overwrite to ensure consistency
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
        "--analysis-dir", args.analysis_dir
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

    # 8. Comparison Plotting (Bar + Stats)
    run_step("plot_comparison_generic.py", [
        "--base-dir", args.base_dir,
        "--config", args.config,
        "--analysis-dir", args.analysis_dir
    ])
    
    print("\n[PIPELINE] All steps completed successfully.")



if __name__ == "__main__":
    main()
