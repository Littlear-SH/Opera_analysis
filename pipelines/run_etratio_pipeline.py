#!/usr/bin/env python3
"""
Run Pipeline for 260717 BLMgp100 ET ratio SH.

Plate layout
------------
40 wells: rows r02–r05 x columns c02–c11.
Grouping is not known yet — config_nfat.json uses provisional per-row group
names, and every metrics CSV keeps the well id in 'position' so groups can be
remapped later without re-processing.

Timepoints
----------
5 measurements, imaged roughly every 24 h:
    0.00 h  46.02 h  23.51 h  68.95 h  93.73 h

Channels
--------
ch01  Alexa 488   → tumor
ch02  Alexa 647   → cell_death   (SYTOX; saturates at 65535 in some wells from 48 h)
ch03  DAPI        → t_cells
ch04  Alexa 568   → nfat         (dim; near-background in mock rows, as expected)
ch05  Brightfield → NOT analysed (absent at 0 h, present from 24 h onward)

Steps
-----
1. process_opera_generic.py   — stitch + max-project the 4 fluorescence channels
2. generate_masks_generic.py  — tumor & T-cell masks
3. watershed_generic.py       — split touching cells
4. analyze_tumor_death_generic.py
5. analyze_tcell_residence_generic.py
6. analyze_tcell_migration_generic.py
7. analyze_nfat_generic.py
"""
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR   = Path(__file__).resolve().parent.parent / "engine"
EXPERIMENT   = Path(__file__).resolve().parent.parent.parent.parent / \
               "cell line NFAT" / "260717 BLMgp100 ET ratio SH"
CONFIG       = EXPERIMENT / "config_nfat.json"
ANALYSIS_DIR = EXPERIMENT / "analysis_output"


def run_step(script: str, extra: list[str] = [],
             use_analysis_dir: bool = True) -> None:
    print(f"\n[PIPELINE] {script} ...", flush=True)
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

    # process_opera_generic uses --output-dir, not --analysis-dir, and requires
    # the output to live under --base-dir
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

    print("\n[PIPELINE] ET ratio experiment pipeline complete.")


if __name__ == "__main__":
    main()
