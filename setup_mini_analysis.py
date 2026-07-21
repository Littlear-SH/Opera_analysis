#!/usr/bin/env python3
"""
Create analysis_output_mini by hard-linking timepoint dirs up to a cutoff hour,
then run all analysis + plotting steps on the mini dir.
"""
import subprocess, sys, shutil, os
from pathlib import Path
import re, argparse

def tp_hours(name):
    m = re.search(r"_(\d+)p(\d+)h", name)
    return float(f"{m.group(1)}.{m.group(2)}") if m else float("inf")

def run_step(script, args, skill_dir, base_dir, config):
    cmd = [sys.executable, str(skill_dir / script),
           "--base-dir", str(base_dir),
           "--config", str(config)] + args
    print(f"\n[MINI] {script} ...")
    ret = subprocess.call(cmd, cwd=skill_dir)
    if ret != 0:
        print(f"[WARN] {script} exited {ret}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--config",   required=True)
    ap.add_argument("--analysis-dir",  required=True, help="source full analysis_output")
    ap.add_argument("--mini-dir",      required=True, help="destination mini output dir")
    ap.add_argument("--max-hours",     type=float, required=True, help="exclude timepoints above this hour")
    args = ap.parse_args()

    skill_dir = Path(__file__).parent
    base_dir  = Path(args.base_dir)
    src       = base_dir / args.analysis_dir
    dst       = base_dir / args.mini_dir

    # ── 1. Build mini timepoint dirs via hard links ──────────────────────────
    dst.mkdir(parents=True, exist_ok=True)
    tp_dirs = sorted(
        [d for d in src.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=lambda d: tp_hours(d.name)
    )
    kept = [d for d in tp_dirs if tp_hours(d.name) <= args.max_hours]
    print(f"Keeping {len(kept)}/{len(tp_dirs)} timepoints (≤ {args.max_hours} h)")

    for tp in kept:
        dst_tp = dst / tp.name
        if dst_tp.exists():
            shutil.rmtree(dst_tp)
        # Hard-link all files recursively (saves disk space)
        os.makedirs(dst_tp, exist_ok=True)
        for well_dir in tp.iterdir():
            if well_dir.is_dir():
                dst_well = dst_tp / well_dir.name
                dst_well.mkdir(exist_ok=True)
                for f in well_dir.iterdir():
                    if f.is_file():
                        dst_f = dst_well / f.name
                        if dst_f.exists():
                            dst_f.unlink()
                        os.link(f, dst_f)
            elif well_dir.is_file():
                dst_f = dst_tp / well_dir.name
                if dst_f.exists():
                    dst_f.unlink()
                os.link(well_dir, dst_f)
        print(f"  linked {tp.name}")

    # ── 2. Copy / filter top-level support files ────────────────────────────
    import csv, io
    for f in src.iterdir():
        if not f.is_file():
            continue
        dst_f = dst / f.name
        if f.name == "run_summary.csv":
            # Filter rows beyond max_hours and fix output_subdir to point to mini
            rows = list(csv.DictReader(f.read_text().splitlines()))
            kept_rows = [r for r in rows if float(r["hours_from_start"]) <= args.max_hours]
            # Rewrite output_subdir to point at the mini dir
            mini_name = Path(args.mini_dir).name
            full_name = Path(args.analysis_dir).name
            for r in kept_rows:
                r["output_subdir"] = r["output_subdir"].replace(full_name, mini_name)
            out = io.StringIO()
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(kept_rows)
            dst_f.write_text(out.getvalue())
            print(f"  filtered run_summary.csv ({len(kept_rows)} rows ≤ {args.max_hours} h)")
        elif not dst_f.exists():
            shutil.copy2(f, dst_f)
            print(f"  copied {f.name}")

    wm_src = src / "watershed_masks"
    wm_dst = dst / "watershed_masks"
    if wm_src.exists() and not wm_dst.exists():
        shutil.copytree(wm_src, wm_dst)
        print("Copied watershed_masks")

    mini_rel = str(Path(args.mini_dir))

    # ── 3. Analysis steps ───────────────────────────────────────────────────
    run_step("analyze_tumor_death_generic.py",
             ["--analysis-dir", mini_rel, "--output-csv", "tumor_death_metrics.csv"],
             skill_dir, base_dir, args.config)

    run_step("analyze_tcell_residence_generic.py",
             ["--analysis-dir", mini_rel],
             skill_dir, base_dir, args.config)

    run_step("analyze_tcell_migration_generic.py",
             ["--analysis-dir", mini_rel],
             skill_dir, base_dir, args.config)

    # ── 4. Plotting ─────────────────────────────────────────────────────────
    run_step("plot_generic.py",
             ["--analysis-dir", mini_rel],
             skill_dir, base_dir, args.config)

    run_step("plot_comparison_generic.py",
             ["--analysis-dir", mini_rel,
              "--figures-dir", str(Path(mini_rel) / "figures_comparisons")],
             skill_dir, base_dir, args.config)

    print(f"\n[MINI] Done → {dst}")

if __name__ == "__main__":
    main()
