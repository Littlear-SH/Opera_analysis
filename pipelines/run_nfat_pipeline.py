#!/usr/bin/env python3
"""
Run Pipeline for 260605 BLM_MM231_HD2595_NFAT SH.

Plate layout
------------
Rows:    r02=BLM-wt  r03=BLM-gp100  r04=MM231-wt  r05=MM231-ROPN1
Columns: c02–c05 = Mock T cells   c06–c09 = TCR-NFAT T cells

Channels
--------
ch01  DAPI            → cell_death
ch02  CellTracker Grn → t_cells
ch03  Alexa 647       → tumor
ch04  Alexa 568       → nfat  (NFAT activation reporter — new)

Steps
-----
1. process_opera_generic.py   — stitch + max-project all channels
2. generate_masks_generic.py  — tumor & T-cell masks
3. watershed_generic.py       — split touching cells
4. analyze_tumor_death_generic.py
5. analyze_tcell_residence_generic.py
6. analyze_tcell_migration_generic.py
7. analyze_nfat_generic.py    — NFAT signal in T-cell mask (new)
"""
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR   = Path(__file__).resolve().parent.parent / "engine"
EXPERIMENT   = Path(__file__).resolve().parent.parent.parent.parent / \
               "cell line NFAT" / "260605 BLM_MM231_HD2595_NFAT SH"
CONFIG       = EXPERIMENT / "config_nfat.json"
ANALYSIS_DIR = EXPERIMENT / "analysis_output"


def run_step(script: str, extra: list[str] = [],
             use_analysis_dir: bool = True) -> None:
    print(f"\n[PIPELINE] {script} ...")
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / script),
        "--config",   str(CONFIG),
        "--base-dir", str(EXPERIMENT),
    ]
    if use_analysis_dir:
        cmd += ["--analysis-dir", str(ANALYSIS_DIR)]
    cmd += extra
    ret = subprocess.call(cmd)
    if ret != 0:
        print(f"[PIPELINE] ERROR in {script} (exit {ret})")
        sys.exit(ret)


def main():
    ANALYSIS_DIR.mkdir(exist_ok=True)

    # process_opera_generic uses --output-dir, not --analysis-dir
    run_step("process_opera_generic.py", [
        "--hs-subdir",     "hs",
        "--output-dir",    str(ANALYSIS_DIR),
        "--overlap",       "0.10",
        "--target-height", "1782",
        "--summary",
    ], use_analysis_dir=False)

    run_step("generate_masks_generic.py", ["--overwrite"])

    run_step("watershed_generic.py")

    run_step("analyze_tumor_death_generic.py")

    run_step("analyze_tcell_residence_generic.py")

    run_step("analyze_tcell_migration_generic.py")

    run_step("analyze_nfat_generic.py")

    print("\n[PIPELINE] NFAT experiment pipeline complete.")


if __name__ == "__main__":
    main()
