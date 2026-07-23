#!/usr/bin/env python3

"""
Run Pipeline for TPK077.
"""
from pathlib import Path
import subprocess
import sys

# --- CONFIGURATION ---
EXPERIMENT_DIR = Path("/Users/huangshaozhuo/Research/PhD/02 Data/Opera/TPK co-culture/260116 TPK077 co-culture SH")
INPUT_DIR = EXPERIMENT_DIR / "hs"
OUTPUT_DIR = EXPERIMENT_DIR / "analysis_output"
CONFIG_PATH = Path("config_tpk077.json")

def _resolve(script_name):
    root = Path(__file__).resolve().parent.parent
    for sub in ("engine", "plots/generic"):
        cand = root / sub / script_name
        if cand.exists():
            return str(cand)
    return script_name

def run_step(script_name, specific_args=[]):
    print(f"\n[PIPELINE] Running {script_name}...")
    cmd = [
        sys.executable, _resolve(script_name),
        "--config", str(CONFIG_PATH),
        "--base-dir", str(EXPERIMENT_DIR),
    ]
    cmd.extend(specific_args)
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
        # sys.exit(1) # Don't exit on error for now to see if other steps can proceed? No, exit is better.
        sys.exit(1)

def main():
    if not INPUT_DIR.exists():
        # Fallback to checking if rawdata exists if hs is missing? No, user said hs.
        print(f"Error: Input directory not found: {INPUT_DIR}")
        # sys.exit(1) # Let it proceed if analysis dir exists, maybe skipping process step?
    
    # 1. Process Opera (Stitching)
    # Needs: --hs-subdir, --output-dir, --overlap...
    run_step("process_opera_generic.py", [
        "--hs-subdir", "hs",
        "--output-dir", "analysis_output",
        "--overlap", "0.10", 
        "--target-height", "1782",
        "--summary"
    ])

    # 2. Generate Masks
    # Needs: --analysis-dir
    run_step("generate_masks_generic.py", [
        "--analysis-dir", "analysis_output"
    ])

    # 3. Watershed
    # Needs: --analysis-dir
    run_step("watershed_generic.py", [
        "--analysis-dir", "analysis_output"
    ])

    # 4. Analysis Scripts
    # Need: --analysis-dir
    analysis_scripts = [
        "analyze_tumor_death_generic.py",
        "analyze_tcell_residence_generic.py",
        "analyze_tcell_migration_generic.py",
        "plot_generic.py",
        "plot_comparison_generic.py"
    ]
    
    for script in analysis_scripts:
        run_step(script, ["--analysis-dir", "analysis_output"])

    print("\n[PIPELINE] TPK077 Pipeline completed successfully.")

if __name__ == "__main__":
    main()
