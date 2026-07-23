#!/usr/bin/env python3
"""
QC Verification Plots — per experiment.

Two outputs per valid position:
  1. Timeline strip (overview): one PNG with all timepoints as columns, 4 rows (channels).
  2. Individual channel images (detail/): one PNG per (position × timepoint × channel).

Position filtering:
  Only include positions that appear in the first timepoint AND at least one subsequent timepoint.
  Positions that exist at 0h but vanish from later timepoints are skipped.

Usage:
  python generate_qc_plots.py --exp TPK072 \
      --base-dir "260130 TPK072 co-culture SH" \
      --analysis-dir "260130 TPK072 co-culture SH/analysis_output" \
      --output-dir "260130 TPK072 co-culture SH/analysis_output/qc_plots"
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tifffile
import pandas as pd
from skimage import measure

from utils import load_config, parse_timepoints

# ── Image helpers ────────────────────────────────────────────────────────────

DOWNSAMPLE_STRIP  = 3   # for the timeline overview strip
DOWNSAMPLE_DETAIL = 2   # for individual channel images (higher res)


def norm(img: np.ndarray, plo: float = 1, phi: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(img, plo), np.percentile(img, phi)
    if hi <= lo:
        return np.zeros_like(img, dtype=float)
    return np.clip((img.astype(float) - lo) / (hi - lo), 0, 1)


def try_read(path: Optional[Path], ds: int = 1) -> Optional[np.ndarray]:
    if path is None or not path.exists():
        return None
    img = tifffile.imread(path)
    if img.ndim == 3:
        img = img.max(axis=0)
    return img[::ds, ::ds] if ds > 1 else img


def resolve(rel: str, base: Path) -> Optional[Path]:
    for root in [base, base.parent]:
        p = root / rel
        if p.exists():
            return p
    return None


def label_rgb(labels: np.ndarray) -> np.ndarray:
    from skimage.color import label2rgb
    return label2rgb(labels, bg_label=0, bg_color=(0, 0, 0))


def compute_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
    labeled = measure.label(mask)
    props = measure.regionprops(labeled)
    if not props:
        return None
    return np.array(max(props, key=lambda p: p.area).centroid, dtype=float)


def draw_sector(ax, center, ref_angle_deg, left_deg, right_deg, radius, color="yellow", lw=1.5):
    ref_rad = np.radians(ref_angle_deg)
    l_rad = np.radians(ref_angle_deg + left_deg)
    r_rad = np.radians(ref_angle_deg + right_deg)
    for a in [l_rad, r_rad]:
        ax.plot([center[1], center[1] + radius * np.cos(a)],
                [center[0], center[0] + radius * np.sin(a)],
                color=color, lw=lw, alpha=0.7)
    theta = np.linspace(l_rad, r_rad if r_rad > l_rad else r_rad + 2 * np.pi, 100)
    ax.plot(center[1] + radius * np.cos(theta),
            center[0] + radius * np.sin(theta),
            color=color, lw=lw, alpha=0.7)


# ── Per-timepoint data loader ─────────────────────────────────────────────────

def load_tp_data(pos: str, tp_info: Dict, base_dir: Path, ws_map: Dict, ds: int) -> Dict:
    """Load all images and masks for one position × timepoint."""
    tp_dir = tp_info["output_subdir"]
    pos_dir = tp_dir / pos
    mask_dir = pos_dir / "masks"

    tumor_img  = try_read(pos_dir / f"{pos}_tumor_max.tiff",      ds)
    tcell_img  = try_read(pos_dir / f"{pos}_t_cells_max.tiff",    ds)
    death_img  = try_read(pos_dir / f"{pos}_cell_death_max.tiff", ds)
    bright_img = try_read(pos_dir / f"{pos}_brightfield_max.tiff",ds)

    tumor_mask = None
    tcell_mask = None
    ws_labels  = None

    pm_csv = tp_dir / "position_masks.csv"
    if pm_csv.exists():
        df_pm = pd.read_csv(pm_csv)
        row_pm = df_pm[df_pm["position"] == pos]
        if not row_pm.empty:
            r = row_pm.iloc[0]
            tm_rel = r.get("tumor_mask", "")
            tc_rel = r.get("t_cell_mask", "")
            if tm_rel and not pd.isna(tm_rel):
                tp_tm = resolve(str(tm_rel), base_dir)
                if tp_tm:
                    tumor_mask = try_read(tp_tm, ds)
            if tc_rel and not pd.isna(tc_rel):
                tp_tc = resolve(str(tc_rel), base_dir)
                if tp_tc:
                    tcell_mask = try_read(tp_tc, ds)

    ws_key = (tp_info["index"], pos)
    if ws_key in ws_map:
        ws_path = resolve(str(ws_map[ws_key]), base_dir)
        if ws_path:
            ws_labels = try_read(ws_path, ds)

    return dict(tumor_img=tumor_img, tcell_img=tcell_img, death_img=death_img,
                bright_img=bright_img, tumor_mask=tumor_mask,
                tcell_mask=tcell_mask, ws_labels=ws_labels)


# ── 1. Timeline strip (overview) ─────────────────────────────────────────────

def render_strip(pos, row_group, valid_tps, base_dir, ws_map,
                 migration_df, masks_0h, output_dir, row_t_cell_types):
    n_tp = len(valid_tps)
    has_tcells = row_t_cell_types.get(pos[:3], "none") != "none"
    n_rows = 4 if has_tcells else 3

    fig, axes = plt.subplots(n_rows, n_tp,
                             figsize=(max(n_tp * 1.6, 12), n_rows * 2.0),
                             gridspec_kw={"hspace": 0.05, "wspace": 0.02},
                             facecolor="black")
    if n_tp == 1:
        axes = axes.reshape(-1, 1)

    fig.suptitle(f"{pos} | {row_group}", color="white", fontsize=9, y=1.01)

    row_labels = ["Tumor+Mask", "T-cells+WS", "SYTOX(Death)"]
    if has_tcells:
        row_labels.append("Migration Sector")
    for ri, lbl in enumerate(row_labels):
        axes[ri, 0].set_ylabel(lbl, color="white", fontsize=6.5,
                                rotation=0, labelpad=60, va="center")

    for tp_i, tp_info in enumerate(valid_tps):
        hours = tp_info["hours_from_start"]
        d = load_tp_data(pos, tp_info, base_dir, ws_map, DOWNSAMPLE_STRIP)

        # Row 0: Tumor + mask contour
        ax0 = axes[0, tp_i]
        if d["tumor_img"] is not None:
            ax0.imshow(norm(d["tumor_img"]), cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        else:
            ax0.set_facecolor("black")
        if d["tumor_mask"] is not None and d["tumor_mask"].max() > 0:
            ax0.contour(d["tumor_mask"] > 0, colors="cyan", linewidths=0.8, levels=[0.5])
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(f"{hours:.0f}h", color="white", fontsize=6, pad=2)
        for s in ax0.spines.values(): s.set_edgecolor("#333")

        # Row 1: T-cells + watershed + mask contour
        ax1 = axes[1, tp_i]
        if d["tcell_img"] is not None:
            ax1.imshow(norm(d["tcell_img"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if d["ws_labels"] is not None and d["ws_labels"].max() > 0:
            ax1.imshow(label_rgb(d["ws_labels"]), alpha=0.5, interpolation="nearest")
        if d["tcell_mask"] is not None and d["tcell_mask"].max() > 0:
            ax1.contour(d["tcell_mask"] > 0, colors="lime", linewidths=0.6, levels=[0.5])
        ax1.set_xticks([]); ax1.set_yticks([])
        for s in ax1.spines.values(): s.set_edgecolor("#333")

        # Row 2: SYTOX — only inside tumor mask (matches analysis metric)
        ax2 = axes[2, tp_i]
        if d["death_img"] is not None and d["tumor_mask"] is not None and d["tumor_mask"].max() > 0:
            masked = d["death_img"].astype(float).copy()
            tmask = (d["tumor_mask"] > 0)
            mean_val = masked[tmask].mean() if tmask.any() else 0.0
            masked[~tmask] = np.nan
            ax2.imshow(norm(d["death_img"]), cmap="viridis", vmin=0, vmax=1,
                       interpolation="nearest", alpha=0.0)  # sets extent
            ax2.imshow(np.where(tmask, norm(d["death_img"]), np.nan),
                       cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax2.contour(tmask, colors="white", linewidths=0.6, levels=[0.5], linestyles="--")
            ax2.text(3, 12, f"{mean_val:.0f}", color="yellow", fontsize=5)
        elif d["death_img"] is not None:
            ax2.imshow(norm(d["death_img"]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        ax2.set_facecolor("black")
        ax2.set_xticks([]); ax2.set_yticks([])
        for s in ax2.spines.values(): s.set_edgecolor("#333")

        # Row 3: Migration sector
        if has_tcells and n_rows == 4:
            ax3 = axes[3, tp_i]
            if d["tcell_img"] is not None:
                ax3.imshow(norm(d["tcell_img"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if migration_df is not None:
                mrow = migration_df[(migration_df["position"] == pos) &
                                     (migration_df["time_index"] == tp_info["index"])]
                if not mrow.empty and pos in masks_0h:
                    cent_0h, _ = masks_0h[pos]
                    mr = mrow.iloc[0]
                    if not pd.isna(mr.get("density_ratio", np.nan)):
                        # Scale centroid to downsampled coords
                        c0 = cent_0h / DOWNSAMPLE_STRIP
                        if d["tumor_mask"] is not None:
                            tc = compute_centroid(d["tumor_mask"] > 0)
                            if tc is not None:
                                ref_v = tc - c0
                                ref_angle = float(np.degrees(np.arctan2(ref_v[0], ref_v[1])))
                                dist = float(np.linalg.norm(ref_v))
                                draw_sector(ax3, c0, ref_angle,
                                            mr.get("left_angle", -30), mr.get("right_angle", 30),
                                            min(dist, max(d["tcell_img"].shape) if d["tcell_img"] is not None else dist),
                                            color="yellow", lw=1.0)
                                ax3.plot(tc[1], tc[0], "cx", ms=6, mew=1.5)
                        ax3.plot(c0[1], c0[0], "r+", ms=6, mew=1.5)
                        dr = mr.get("density_ratio", np.nan)
                        ax3.text(5, 15, f"DR={dr:.2f}" if not np.isnan(dr) else "DR=n/a",
                                 color="yellow", fontsize=5)
            if d["ws_labels"] is not None and d["ws_labels"].max() > 0:
                ax3.imshow(label_rgb(d["ws_labels"]), alpha=0.35, interpolation="nearest")
            ax3.set_xticks([]); ax3.set_yticks([])
            for s in ax3.spines.values(): s.set_edgecolor("#333")

    plt.tight_layout(pad=0.3)
    out = output_dir / "overview" / f"qc_{pos}_{row_group}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print(f"  Strip: {out.name}")


# ── 2. Individual per-channel per-timepoint images ────────────────────────────

def render_individual(pos, row_group, valid_tps, base_dir, ws_map,
                      migration_df, masks_0h, output_dir, row_t_cell_types):
    """
    For each timepoint, save one image per channel:
      - tumor.png  : tumor channel + mask contour (cyan)
      - tcells.png : t-cell channel + watershed overlay + mask contour (lime)
      - sytox.png  : death/SYTOX channel + tumor contour (white dashed)
      - sector.png : migration sector visualization (TIL wells only)
    Output dir: detail/{pos}_{row_group}/{hours:.0f}h_{channel}.png
    """
    has_tcells = row_t_cell_types.get(pos[:3], "none") != "none"
    pos_dir = output_dir / "detail" / f"{pos}_{row_group}"
    pos_dir.mkdir(parents=True, exist_ok=True)

    for tp_info in valid_tps:
        hours = tp_info["hours_from_start"]
        tag   = f"{hours:.0f}h"
        d = load_tp_data(pos, tp_info, base_dir, ws_map, DOWNSAMPLE_DETAIL)

        # ── tumor ────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), facecolor="black")
        ax.set_facecolor("black")
        if d["tumor_img"] is not None:
            ax.imshow(norm(d["tumor_img"]), cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        if d["tumor_mask"] is not None and d["tumor_mask"].max() > 0:
            ax.contour(d["tumor_mask"] > 0, colors="cyan", linewidths=1.0, levels=[0.5])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{pos} | {row_group} | {tag} | Tumor", color="white", fontsize=8)
        fig.savefig(pos_dir / f"{tag}_tumor.png", dpi=100, bbox_inches="tight", facecolor="black")
        plt.close(fig)

        # ── t-cells ──────────────────────────────────────────────────────────
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), facecolor="black")
        ax.set_facecolor("black")
        if d["tcell_img"] is not None:
            ax.imshow(norm(d["tcell_img"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        elif d["bright_img"] is not None:
            # Fallback: show brightfield when t-cell channel unavailable (e.g. 0h TPK072)
            ax.imshow(norm(d["bright_img"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.text(5, 20, "no t-cell ch → BF", color="yellow", fontsize=7)
        if d["ws_labels"] is not None and d["ws_labels"].max() > 0:
            ax.imshow(label_rgb(d["ws_labels"]), alpha=0.5, interpolation="nearest")
        if d["tcell_mask"] is not None and d["tcell_mask"].max() > 0:
            ax.contour(d["tcell_mask"] > 0, colors="lime", linewidths=0.8, levels=[0.5])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{pos} | {row_group} | {tag} | T-cells", color="white", fontsize=8)
        fig.savefig(pos_dir / f"{tag}_tcells.png", dpi=100, bbox_inches="tight", facecolor="black")
        plt.close(fig)

        # ── SYTOX — only inside tumor mask ───────────────────────────────────
        fig, ax = plt.subplots(1, 1, figsize=(6, 4), facecolor="black")
        ax.set_facecolor("black")
        if d["death_img"] is not None and d["tumor_mask"] is not None and d["tumor_mask"].max() > 0:
            tmask = (d["tumor_mask"] > 0)
            mean_val = d["death_img"].astype(float)[tmask].mean()
            ax.imshow(np.where(tmask, norm(d["death_img"]), np.nan),
                      cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax.contour(tmask, colors="white", linewidths=0.8, levels=[0.5], linestyles="--")
            ax.text(5, 20, f"mean inside = {mean_val:.1f}", color="yellow", fontsize=8)
        elif d["death_img"] is not None:
            ax.imshow(norm(d["death_img"]), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax.text(5, 20, "no tumor mask", color="red", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{pos} | {row_group} | {tag} | SYTOX (inside tumor mask)", color="white", fontsize=8)
        fig.savefig(pos_dir / f"{tag}_sytox.png", dpi=100, bbox_inches="tight", facecolor="black")
        plt.close(fig)

        # ── Migration sector (TIL wells only) ────────────────────────────────
        if has_tcells:
            fig, ax = plt.subplots(1, 1, figsize=(6, 4), facecolor="black")
            ax.set_facecolor("black")
            if d["tcell_img"] is not None:
                ax.imshow(norm(d["tcell_img"]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if d["ws_labels"] is not None and d["ws_labels"].max() > 0:
                ax.imshow(label_rgb(d["ws_labels"]), alpha=0.35, interpolation="nearest")

            dr_text = "no data"
            if migration_df is not None and pos in masks_0h:
                mrow = migration_df[(migration_df["position"] == pos) &
                                     (migration_df["time_index"] == tp_info["index"])]
                if not mrow.empty:
                    mr = mrow.iloc[0]
                    dr = mr.get("density_ratio", np.nan)
                    dr_text = f"DR={dr:.2f}" if not pd.isna(dr) else "DR=n/a"
                    if not pd.isna(dr):
                        cent_0h, _ = masks_0h[pos]
                        c0 = cent_0h / DOWNSAMPLE_DETAIL
                        if d["tumor_mask"] is not None:
                            tc = compute_centroid(d["tumor_mask"] > 0)
                            if tc is not None:
                                ref_v = tc - c0
                                ref_angle = float(np.degrees(np.arctan2(ref_v[0], ref_v[1])))
                                dist = float(np.linalg.norm(ref_v))
                                sh = d["tcell_img"].shape if d["tcell_img"] is not None else d["tumor_mask"].shape
                                draw_sector(ax, c0, ref_angle,
                                            mr.get("left_angle", -30), mr.get("right_angle", 30),
                                            min(dist, max(sh)), color="yellow", lw=1.5)
                                ax.plot(tc[1], tc[0], "cx", ms=8, mew=2)
                        ax.plot(c0[1], c0[0], "r+", ms=8, mew=2)
                        # Count labels
                        bc = int(mr.get("between_count", 0))
                        oc = int(mr.get("outside_count", 0))
                        ax.text(5, 25,
                                f"{dr_text}  between={bc}  outside={oc}",
                                color="yellow", fontsize=7)

            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{pos} | {row_group} | {tag} | Migration ({dr_text})", color="white", fontsize=8)
            fig.savefig(pos_dir / f"{tag}_sector.png", dpi=100, bbox_inches="tight", facecolor="black")
            plt.close(fig)

    print(f"  Detail images: {pos_dir.name}/ ({len(valid_tps)} timepoints)")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp",          default="TPK")
    parser.add_argument("--config",       type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir",     type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output"))
    parser.add_argument("--output-dir",   type=Path, default=Path("analysis_output/qc_plots"))
    parser.add_argument("--strip-only",   action="store_true", help="Skip individual images")
    parser.add_argument("--detail-only",  action="store_true", help="Skip strip overview")
    args = parser.parse_args()

    base = args.base_dir.resolve()
    _ad = Path(args.analysis_dir)
    analysis_dir = (_ad if _ad.is_absolute() else (Path.cwd() / _ad)).resolve()
    _od = Path(args.output_dir)
    output_dir   = (_od if _od.is_absolute() else (Path.cwd() / _od)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    summary_path = analysis_dir / "run_summary.csv"

    import csv as _csv
    effective_base = base
    with open(summary_path) as f:
        reader = _csv.DictReader(f)
        for row in reader:
            if row.get("output_subdir", "").startswith(base.name):
                effective_base = base.parent
            break

    timepoints = parse_timepoints(summary_path, effective_base)
    row_groups = config.get("row_groups", {})
    row_t_cell_types = config.get("row_t_cell_types", {})

    # Watershed map
    ws_map: Dict = {}
    ws_csv = analysis_dir / "tcell_watershed_counts.csv"
    if ws_csv.exists():
        df_ws = pd.read_csv(ws_csv)
        for _, r in df_ws.iterrows():
            ws_map[(int(r["time_index"]), r["position"])] = r["watershed_mask_path"]

    # Migration data
    mig_csv = analysis_dir / "tcell_migration_metrics_v3.csv"
    migration_df = pd.read_csv(mig_csv) if mig_csv.exists() else None

    # Collect 0h centroids — try t_cell_cluster0h_mask_path first, fall back to earliest valid t_cell_mask
    masks_0h: Dict = {}
    MAX_FRAC = 0.10

    def _try_load_centroid(mask_rel, base_dir):
        if not mask_rel or pd.isna(mask_rel):
            return None
        mp = resolve(str(mask_rel), base_dir)
        if mp is None:
            return None
        m = tifffile.imread(mp) > 0
        if m.size > 0 and m.mean() > MAX_FRAC:
            return None
        return compute_centroid(m), mp

    t0_tps = [tp for tp in timepoints if abs(tp["hours_from_start"]) < 0.1]
    for tp in t0_tps:
        pm_csv = tp["output_subdir"] / "position_masks.csv"
        if not pm_csv.exists():
            continue
        df_pm = pd.read_csv(pm_csv)
        for _, r in df_pm.iterrows():
            pos = r["position"]
            if pos in masks_0h:
                continue
            for col in ["t_cell_cluster0h_mask_path", "t_cell_mask"]:
                result = _try_load_centroid(r.get(col), effective_base)
                if result and result[0] is not None:
                    masks_0h[pos] = result
                    break

    # Fallback: if no 0h centroids, use earliest valid timepoint
    if not masks_0h:
        for tp in sorted(timepoints, key=lambda x: x["hours_from_start"]):
            if abs(tp["hours_from_start"]) < 0.1:
                continue
            pm_csv = tp["output_subdir"] / "position_masks.csv"
            if not pm_csv.exists():
                continue
            df_pm = pd.read_csv(pm_csv)
            found = {}
            for _, r in df_pm.iterrows():
                pos = r["position"]
                for col in ["t_cell_cluster0h_mask_path", "t_cell_mask"]:
                    result = _try_load_centroid(r.get(col), effective_base)
                    if result and result[0] is not None:
                        found[pos] = result
                        break
            if found:
                print(f"  QC: using t={tp['hours_from_start']:.1f}h as 0h centroid reference "
                      f"({len(found)} positions)")
                masks_0h.update(found)
                break

    # ── Build position list, filtering out positions absent at later timepoints ──
    first_tp = timepoints[0]
    pm_0h = first_tp["output_subdir"] / "position_masks.csv"
    if not pm_0h.exists():
        print("No position_masks.csv at first timepoint.")
        return

    positions_0h = set(pd.read_csv(pm_0h)["position"].tolist())

    # Gather positions present at each later timepoint
    positions_later: Dict[str, set] = {}
    for tp in timepoints[1:]:
        pm = tp["output_subdir"] / "position_masks.csv"
        if not pm.exists():
            continue
        for pos in pd.read_csv(pm)["position"].tolist():
            positions_later.setdefault(pos, set()).add(tp["index"])

    # A position is valid if it has data at 0h AND at least one later timepoint
    valid_positions = sorted([p for p in positions_0h if p in positions_later])
    skipped = sorted(positions_0h - set(valid_positions))
    if skipped:
        print(f"  Skipping {len(skipped)} positions (0h only, no later data): {', '.join(skipped)}")

    # For each position, compute the subset of valid timepoints
    all_tp_positions = set(valid_positions)
    def get_valid_tps(pos):
        """Return timepoints where this position has a position_masks entry."""
        tps = []
        for tp in timepoints:
            pm = tp["output_subdir"] / "position_masks.csv"
            if not pm.exists():
                continue
            if pos in pd.read_csv(pm)["position"].values:
                tps.append(tp)
        return tps

    # ── Load row_group per position from first available timepoint ───────────
    pos_rg = {}
    for tp in timepoints:
        pm = tp["output_subdir"] / "position_masks.csv"
        if not pm.exists():
            continue
        df_pm = pd.read_csv(pm)
        for _, r in df_pm.iterrows():
            pos = r["position"]
            if pos not in pos_rg:
                rg = r.get("row_group", "") or row_groups.get(pos[:3], "")
                pos_rg[pos] = rg

    print(f"\nGenerating QC plots for {len(valid_positions)} positions × {len(timepoints)} timepoints")
    print(f"Output: {output_dir}")

    for i, pos in enumerate(valid_positions, 1):
        rg = pos_rg.get(pos, row_groups.get(pos[:3], ""))
        valid_tps = get_valid_tps(pos)
        print(f"\n[{i}/{len(valid_positions)}] {pos} ({rg}) — {len(valid_tps)} timepoints")

        if not args.detail_only:
            render_strip(pos, rg, valid_tps, effective_base, ws_map,
                         migration_df, masks_0h, output_dir, row_t_cell_types)
        if not args.strip_only:
            render_individual(pos, rg, valid_tps, effective_base, ws_map,
                              migration_df, masks_0h, output_dir, row_t_cell_types)

    print(f"\nDone. QC plots saved to {output_dir}")


if __name__ == "__main__":
    main()
