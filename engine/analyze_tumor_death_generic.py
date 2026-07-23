#!/usr/bin/env python3

"""
Generic Tumor Death Analysis.
Quantifies SYTOX signal inside tumor masks.

Metrics computed
----------------
1. death_intensity_mean        : mean SYTOX inside *current* tumor mask
                                 (confound: mask shrinks as cells die)
2. death_sum_per_0h_area       : total SYTOX inside current mask / 0h tumor area
                                 (stable denominator, reflects cumulative death better)
3. death_in_0h_mask            : mean SYTOX inside the *fixed* 0h tumor mask region
                                 (captures signal where tumor originally was, including cleared cells)
4. tumor_area_fraction         : current tumor area / 0h tumor area
                                 (proxy for cumulative cell loss; 1.0 = no loss)
5. tumor_area_loss_fraction    : 1 - tumor_area_fraction
                                 (0 = no loss, 1 = complete loss)
6. death_rate_per_hour         : d(death_sum_per_0h_area)/dt  [per hour]
"""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import tifffile
import pandas as pd

from utils import load_config, parse_timepoints, ensure_dir


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_mask(path: Path) -> np.ndarray:
    mask = tifffile.imread(path) > 0
    if mask.ndim == 3:
        mask = np.max(mask, axis=0)
    return mask.astype(bool)


def align_mask(mask: np.ndarray, target_shape: tuple) -> np.ndarray:
    if mask.shape == target_shape:
        return mask
    aligned = np.zeros(target_shape, dtype=mask.dtype)
    r = min(mask.shape[0], target_shape[0])
    c = min(mask.shape[1], target_shape[1])
    aligned[:r, :c] = mask[:r, :c]
    return aligned


def find_sytox_label(config: dict) -> str:
    for lbl in config.get("channel_labels", {}).values():
        if "sytox" in lbl.lower() or "death" in lbl.lower():
            return lbl
    return config.get("channel_labels", {}).get("ch1", "ch1")


def collect_0h_data(timepoints: list, base_dir: Path, sytox_label: str) -> dict:
    """
    Return {position: (tumor_mask_0h, tumor_area_0h_px)} from the earliest timepoint.
    tumor_mask_0h is a boolean ndarray aligned to the SYTOX image shape at 0h.
    """
    t0_infos = sorted(
        [tp for tp in timepoints if abs(tp["hours_from_start"]) < 0.1],
        key=lambda x: x["hours_from_start"],
    )
    if not t0_infos:
        t0_infos = [min(timepoints, key=lambda x: x["hours_from_start"])]

    data = {}
    for info in t0_infos:
        tp_dir = info["output_subdir"]
        pos_masks = tp_dir / "position_masks.csv"
        if not pos_masks.exists():
            continue
        df_m = pd.read_csv(pos_masks)
        for _, row in df_m.iterrows():
            pos = row["position"]
            if pos in data:
                continue
            tumor_rel = row.get("tumor_mask")
            if not tumor_rel or str(tumor_rel) == "nan":
                continue
            tumor_path = base_dir / tumor_rel
            if not tumor_path.exists():
                continue
            # Load SYTOX image to get shape reference
            sytox_path = tp_dir / pos / f"{pos}_{sytox_label}_max.tiff"
            if not sytox_path.exists():
                continue
            sytox_shape = tifffile.imread(sytox_path).shape[-2:]  # (H, W)
            mask = align_mask(ensure_mask(tumor_path), sytox_shape)
            area = int(mask.sum())
            if area == 0:
                continue
            data[pos] = (mask, area)

    return data


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def _detect_base(base_dir: Path, summary_path: Path) -> Path:
    """Handle experiments where output_subdir already includes the experiment folder prefix."""
    import csv as _csv
    try:
        with open(summary_path, newline="") as f:
            for row in _csv.DictReader(f):
                if row.get("output_subdir", "").startswith(base_dir.name):
                    return base_dir.parent
                break
    except Exception:
        pass
    return base_dir


def analyze(base_dir: Path, analysis_dir: Path, output_csv: Path, config: dict):
    summary_path = analysis_dir / "run_summary.csv"
    effective_base = _detect_base(base_dir, summary_path)
    timepoints = parse_timepoints(summary_path, effective_base)

    sytox_label = find_sytox_label(config)

    # Collect 0h reference data (fixed mask + area per position)
    ref_0h = collect_0h_data(timepoints, effective_base, sytox_label)
    print(f"0h reference loaded for {len(ref_0h)} positions.")

    records = []
    previous_sytox = {}  # pos -> (hours, death_sum_per_0h_area)

    for info in timepoints:
        timepoint_dir = info["output_subdir"]
        base_dir = effective_base  # use resolved base throughout
        pos_masks = timepoint_dir / "position_masks.csv"
        if not pos_masks.exists():
            continue

        df_masks = pd.read_csv(pos_masks)
        # Build lookup once per timepoint
        masks_lookup = {r["position"]: r for _, r in df_masks.iterrows()}

        pos_outputs = timepoint_dir / "position_outputs.csv"
        if not pos_outputs.exists():
            continue
        df_out = pd.read_csv(pos_outputs)

        for _, row in df_out.iterrows():
            pos_name = row["position"]
            masks_row = masks_lookup.get(pos_name)
            if masks_row is None:
                continue

            row_group = masks_row.get("row_group", row.get("row_group", ""))
            tumor_rel = masks_row.get("tumor_mask")
            if not tumor_rel or str(tumor_rel) == "nan":
                continue

            sytox_path = timepoint_dir / pos_name / f"{pos_name}_{sytox_label}_max.tiff"
            if not sytox_path.exists():
                continue

            tumor_path = base_dir / tumor_rel
            if not tumor_path.exists():
                continue

            sytox_img = tifffile.imread(sytox_path).astype(np.float32)
            if sytox_img.ndim == 3:
                sytox_img = sytox_img.max(axis=0)

            current_mask = align_mask(ensure_mask(tumor_path), sytox_img.shape)
            current_area = int(current_mask.sum())
            safe_current = current_area if current_area > 0 else 1

            # ── Metric 1: mean inside current mask ──────────────────────────
            death_mean_current = float(sytox_img[current_mask].mean()) if current_area > 0 else 0.0
            death_sum_current  = float(sytox_img[current_mask].sum())

            # ── Metrics 2 & 3 & 4/5: 0h-normalised ─────────────────────────
            if pos_name in ref_0h:
                mask_0h, area_0h = ref_0h[pos_name]
                mask_0h_aligned = align_mask(mask_0h, sytox_img.shape)

                # 2. total SYTOX inside current mask, normalised by 0h area
                death_sum_per_0h = death_sum_current / area_0h

                # 3. mean SYTOX inside *fixed* 0h mask region
                death_in_0h_mask = float(sytox_img[mask_0h_aligned].mean()) if area_0h > 0 else 0.0

                # 4/5. tumor area loss
                tumor_area_frac  = current_area / area_0h
                tumor_area_loss  = 1.0 - tumor_area_frac
            else:
                area_0h          = safe_current
                death_sum_per_0h = death_sum_current / safe_current
                death_in_0h_mask = death_mean_current
                tumor_area_frac  = 1.0
                tumor_area_loss  = 0.0

            # ── Metric 6: death rate (on 0h-normalised sum) ─────────────────
            death_rate = 0.0
            prev = previous_sytox.get(pos_name)
            if prev:
                prev_h, prev_val = prev
                dt = info["hours_from_start"] - prev_h
                if dt > 0:
                    death_rate = (death_sum_per_0h - prev_val) / dt
            previous_sytox[pos_name] = (info["hours_from_start"], death_sum_per_0h)

            records.append({
                "time_index":            info["index"],
                "hours":                 info["hours_from_start"],
                "position":              pos_name,
                "row_group":             row_group,
                # areas
                "tumor_area_px":         current_area,
                "tumor_area_0h_px":      area_0h,
                "tumor_area_fraction":   round(tumor_area_frac, 6),
                "tumor_area_loss":       round(tumor_area_loss, 6),
                # Metric 1 — current mask
                "death_intensity_mean":  death_mean_current,
                "death_intensity_sum":   death_sum_current,
                # Metric 2 — current sum / 0h area
                "death_sum_per_0h_area": death_sum_per_0h,
                # Metric 3 — fixed 0h mask region
                "death_in_0h_mask":      death_in_0h_mask,
                # Metric 6 — rate
                "death_rate_per_hour":   death_rate,
            })

    if not records:
        print("No records produced.")
        return

    df = pd.DataFrame(records)

    # Fold-change vs position's own 0h value (for each 0h-normalised metric)
    for col, fc_col in [
        ("death_intensity_mean",  "death_mean_fc"),
        ("death_sum_per_0h_area", "death_0h_norm_fc"),
        ("death_in_0h_mask",      "death_0h_mask_fc"),
    ]:
        baseline = {}
        for pos, g in df.groupby("position"):
            row0 = g.loc[g["hours"].idxmin()]
            v = row0[col]
            if v > 0:
                baseline[pos] = v
        df[fc_col] = df.apply(
            lambda r: r[col] / baseline[r["position"]] if r["position"] in baseline else np.nan,
            axis=1,
        )

    ensure_dir(analysis_dir)
    out_path = analysis_dir / output_csv
    df.to_csv(out_path, index=False)
    print(f"Saved tumor death metrics to {out_path}")
    print(f"Columns: {df.columns.tolist()}")


def main():
    parser = argparse.ArgumentParser(description="Analyze Tumor Death — multi-metric")
    parser.add_argument("--config",       type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir",     type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--output-csv",   type=Path, default="tumor_death_metrics.csv")

    args = parser.parse_args()
    config = load_config(args.config)
    analyze(
        args.base_dir.resolve(),
        (args.base_dir / args.analysis_dir).resolve(),
        args.output_csv,
        config,
    )


if __name__ == "__main__":
    main()
