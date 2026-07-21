#!/usr/bin/env python3
"""
make_timelapse.py
=================
Generate a false-colour time-lapse video from Opera Phenix max-projection images.

Colour scheme
-------------
  tumor      → green   (CellTracker Green)
  t_cells    → cyan    (CellTracker Blue)
  cell_death → red     (SYTOX / death marker)
  (brightfield is used as a faint grey background)

Contrast normalisation
----------------------
Per-channel vmin / vmax are derived from the 0 h timepoint:
  vmin = 0.5th percentile at 0 h
  vmax = 99.5th percentile at 0 h
All subsequent frames use the same scale so brightness changes are meaningful.

Output
------
<outdir>/<well>_timelapse.mp4   (H.264, via ffmpeg)
<outdir>/frames/                PNG frames (kept for inspection)

Usage
-----
python make_timelapse.py \\
    --analysis-dir  /path/to/analysis_output \\
    --well          r04c07 \\
    --fps           4 \\
    --outdir        /path/to/Figure
"""
from __future__ import annotations
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── channel → display colour mapping ─────────────────────────────────────────
CHANNEL_COLORS = {
    "tumor":      (0.1, 0.9, 0.1),   # green
    "t_cells":    (0.2, 0.8, 1.0),   # cyan
    "cell_death": (1.0, 0.15, 0.15), # red
}
BF_WEIGHT = 0.18   # how strongly to blend brightfield into background


def load_img(path: Path) -> np.ndarray | None:
    if path and path.exists():
        return tifffile.imread(path).astype(np.float32)
    return None


def percentile_range(img: np.ndarray, lo: float = 0.5, hi: float = 99.5):
    flat = img[img > 0] if (img > 0).any() else img.flatten()
    return float(np.percentile(flat, lo)), float(np.percentile(flat, hi))


def norm(img: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Clip and normalise to [0, 1]."""
    if vmax <= vmin:
        return np.zeros_like(img)
    return np.clip((img - vmin) / (vmax - vmin), 0, 1)


def make_rgb(imgs: dict[str, np.ndarray],
             ranges: dict[str, tuple[float, float]],
             skip: set[str] | None = None,
             death_scale: float = 1.0,
             tcell_scale: float = 1.0) -> np.ndarray:
    """
    Composite false-colour RGB from channel images.
    skip        : channels to exclude (e.g. {'t_cells'} for tumour-only wells).
    death_scale : multiplier on the cell_death intensity (0–1 to dim red, default 1.0).
    tcell_scale : multiplier on the t_cells intensity (>1 to brighten cyan, default 1.0).
    """
    skip = skip or set()
    h = w = None
    for img in imgs.values():
        if img is not None:
            h, w = img.shape[:2]
            break
    if h is None:
        raise ValueError("No images provided")

    rgb = np.zeros((h, w, 3), dtype=np.float32)

    # Grey brightfield background
    bf = imgs.get("brightfield")
    if bf is not None and "brightfield" not in skip:
        vmin, vmax = ranges.get("brightfield", percentile_range(bf))
        grey = norm(bf, vmin, vmax) * BF_WEIGHT
        rgb[..., 0] += grey
        rgb[..., 1] += grey
        rgb[..., 2] += grey

    # Fluorescence overlays
    for ch, color in CHANNEL_COLORS.items():
        if ch in skip:
            continue
        img = imgs.get(ch)
        if img is None:
            continue
        vmin, vmax = ranges.get(ch, percentile_range(img))
        intensity = norm(img, vmin, vmax)
        if ch == "cell_death":
            intensity = intensity * death_scale
        elif ch == "t_cells":
            intensity = np.clip(intensity * tcell_scale, 0, 1)
        for ci, c in enumerate(color):
            rgb[..., ci] += intensity * c

    return np.clip(rgb, 0, 1)


def render_frame(rgb: np.ndarray, hours: float, well: str,
                 frame_path: Path, dpi: int = 150) -> None:
    h, w = rgb.shape[:2]
    fig_w = w / dpi
    fig_h = h / dpi + 0.55   # extra for legend bar

    fig, ax = plt.subplots(figsize=(fig_w, fig_h),
                           gridspec_kw={"bottom": 0.55 / fig_h})
    ax.imshow(rgb, interpolation="bilinear")
    ax.axis("off")

    # Time stamp — round to nearest 4 h for display
    disp_h = round(hours / 4) * 4
    ax.text(0.01, 0.98, f"{disp_h:g} h", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color="white",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.5))

    # Well label
    ax.text(0.99, 0.98, well, transform=ax.transAxes,
            fontsize=7, color="white", va="top", ha="right", alpha=0.7)

    # Legend
    patches = [mpatches.Patch(color=c, label=ch.replace("_", " ").title())
               for ch, c in CHANNEL_COLORS.items()]
    ax.legend(handles=patches, loc="lower left", fontsize=7,
              framealpha=0.5, facecolor="black", labelcolor="white",
              borderpad=0.4, handlelength=1.2, handleheight=0.8)

    fig.patch.set_facecolor("black")
    fig.savefig(frame_path, dpi=dpi, bbox_inches="tight",
                facecolor="black", pad_inches=0.02)
    plt.close(fig)


def render_sidebyside(rgb_left: np.ndarray, rgb_right: np.ndarray,
                      hours: float, label_left: str, label_right: str,
                      frame_path: Path, dpi: int = 150) -> None:
    """Render two RGB arrays side by side with panel labels and shared legend."""
    h = max(rgb_left.shape[0], rgb_right.shape[0])
    # Pad shorter image to same height
    def pad_h(rgb, target_h):
        if rgb.shape[0] == target_h:
            return rgb
        pad = np.zeros((target_h - rgb.shape[0], rgb.shape[1], 3), dtype=rgb.dtype)
        return np.vstack([rgb, pad])

    left  = pad_h(rgb_left,  h)
    right = pad_h(rgb_right, h)
    gap   = np.zeros((h, 6, 3), dtype=np.float32)   # thin black separator
    composite = np.hstack([left, gap, right])

    cw, ch_ = composite.shape[1], composite.shape[0]
    fig_w = cw / dpi
    fig_h = ch_ / dpi + 0.65

    fig, ax = plt.subplots(figsize=(fig_w, fig_h),
                           gridspec_kw={"bottom": 0.65 / fig_h})
    ax.imshow(composite, interpolation="bilinear")
    ax.axis("off")

    # Time stamp (top-left) — round to nearest 4 h for display
    disp_h = round(hours / 4) * 4
    ax.text(0.01, 0.99, f"{disp_h:g} h", transform=ax.transAxes,
            fontsize=11, fontweight="bold", color="white", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55))

    # Panel labels (centred over each half)
    lw_frac = rgb_left.shape[1] / cw
    ax.text(lw_frac / 2, 0.02, label_left, transform=ax.transAxes,
            fontsize=9, fontweight="bold", color="white", va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.45))
    ax.text(lw_frac + (1 - lw_frac) / 2, 0.02, label_right,
            transform=ax.transAxes,
            fontsize=9, fontweight="bold", color="white", va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.45))

    # Legend (bottom-right)
    patches = [mpatches.Patch(color=c, label=ch.replace("_", " ").title())
               for ch, c in CHANNEL_COLORS.items()]
    ax.legend(handles=patches, loc="lower right", fontsize=7,
              framealpha=0.5, facecolor="black", labelcolor="white",
              borderpad=0.4, handlelength=1.2, handleheight=0.8)

    fig.patch.set_facecolor("black")
    fig.savefig(frame_path, dpi=dpi, bbox_inches="tight",
                facecolor="black", pad_inches=0.02)
    plt.close(fig)


def make_video(frame_dir: Path, out_path: Path, fps: int) -> None:
    frames = sorted(frame_dir.glob("frame_*.png"))
    if not frames:
        print(f"[WARN] No frames in {frame_dir}")
        return

    # Try system ffmpeg first
    pattern = str(frame_dir / "frame_%04d.png")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", pattern,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"Video saved → {out_path}")
        return
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Fallback: imageio
    try:
        import imageio
        import numpy as np
        imgs = [imageio.imread(str(f)) for f in frames]
        # Ensure even dimensions for H.264
        h, w = imgs[0].shape[:2]
        ph, pw = h + h % 2, w + w % 2
        if ph != h or pw != w:
            padded = []
            for im in imgs:
                p = np.zeros((ph, pw, im.shape[2]), dtype=im.dtype)
                p[:h, :w] = im
                padded.append(p)
            imgs = padded
        imageio.mimwrite(str(out_path), imgs, fps=fps, quality=8,
                         codec="libx264", pixelformat="yuv420p")
        print(f"Video saved (imageio) → {out_path}")
    except Exception as e:
        print(f"[imageio] {e}\nFrames kept in {frame_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", required=True)
    ap.add_argument("--well",         required=True, help="e.g. r04c07")
    ap.add_argument("--fps",          type=int, default=4)
    ap.add_argument("--outdir",       required=True)
    ap.add_argument("--dpi",          type=int, default=150)
    ap.add_argument("--cal-hours",    type=float, default=0.0,
                    help="Hour to use for contrast calibration (default 0 = first frame)")
    ap.add_argument("--cal-death-hours", type=float, default=None,
                    help="Override calibration hour for cell_death channel only "
                         "(e.g. 999 = last frame). If omitted, uses --cal-hours.")
    ap.add_argument("--compare-well", default=None,
                    help="Second well to place side-by-side (left panel). "
                         "Uses the SAME contrast ranges as --well for fair comparison.")
    ap.add_argument("--compare-label", default=None,
                    help="Label for the comparison (left) panel, e.g. 'Tumour only'")
    ap.add_argument("--main-label", default=None,
                    help="Label for the main (right) panel, e.g. '+ TILs'. Defaults to well ID.")
    ap.add_argument("--compare-skip-channels", default="",
                    help="Comma-separated channels to hide in the compare panel, "
                         "e.g. 't_cells' for tumour-only wells")
    ap.add_argument("--skip-channels", default="",
                    help="Comma-separated channels to hide in the MAIN well, "
                         "e.g. 't_cells' for tumour-only wells")
    ap.add_argument("--death-scale", type=float, default=1.0,
                    help="Multiplier on cell_death channel intensity (0–1 to dim red, default 1.0)")
    ap.add_argument("--tcell-scale", type=float, default=1.0,
                    help="Multiplier on t_cells channel intensity (>1 to brighten cyan, default 1.0)")
    ap.add_argument("--cal-tumor-well", default=None,
                    help="Well to use for tumor channel calibration (e.g. a tumour-only well). "
                         "If omitted, uses --well.")
    ap.add_argument("--cal-tumor-hours", type=float, default=48.0,
                    help="Hour to calibrate tumor channel from --cal-tumor-well (default 48 h)")
    args = ap.parse_args()

    adir    = Path(args.analysis_dir)
    outdir  = Path(args.outdir)
    well    = args.well
    frame_dir = outdir / "frames" / well
    frame_dir.mkdir(parents=True, exist_ok=True)

    # Discover timepoint directories, sorted by hour
    def tp_hours(d: Path) -> float:
        m = re.search(r"_(\d+)p(\d+)h", d.name)
        return float(f"{m.group(1)}.{m.group(2)}") if m else float("inf")

    tp_dirs = sorted(
        [d for d in adir.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)],
        key=tp_hours,
    )

    if not tp_dirs:
        sys.exit("No timepoint directories found.")

    # ── pick calibration timepoints ────────────────────────────────────────
    cal_target = args.cal_hours
    tp0 = min(tp_dirs, key=lambda d: abs(tp_hours(d) - cal_target))
    print(f"Default calibration:  {tp0.name} ({tp_hours(tp0):.1f} h)  [target={cal_target} h]")

    # Death-channel override: very large number = last timepoint
    if args.cal_death_hours is not None:
        if args.cal_death_hours >= 9999:
            tp_death = tp_dirs[-1]
        else:
            tp_death = min(tp_dirs, key=lambda d: abs(tp_hours(d) - args.cal_death_hours))
        print(f"Death channel cal:    {tp_death.name} ({tp_hours(tp_death):.1f} h)  [last frame]")
    else:
        tp_death = tp0

    # Tumor-channel calibration well/timepoint (separate from main well)
    if args.cal_tumor_well:
        if args.cal_tumor_hours >= 9999:
            tp_tumor = tp_dirs[-1]
        else:
            tp_tumor = min(tp_dirs, key=lambda d: abs(tp_hours(d) - args.cal_tumor_hours))
        tumor_cal_well = args.cal_tumor_well
        print(f"Tumor channel cal:    {tp_tumor.name} ({tp_hours(tp_tumor):.1f} h)  "
              f"[well={tumor_cal_well}, target={args.cal_tumor_hours} h]")
    else:
        tp_tumor = tp0
        tumor_cal_well = well

    channels = ["tumor", "t_cells", "cell_death", "brightfield"]
    ranges: dict[str, tuple[float, float]] = {}

    for ch in channels:
        if ch == "cell_death":
            cal_tp, cal_well = tp_death, well
        elif ch == "tumor":
            cal_tp, cal_well = tp_tumor, tumor_cal_well
        else:
            cal_tp, cal_well = tp0, well
        f = list((cal_tp / cal_well).glob(f"*_{ch}_max.tiff")) or \
            list((cal_tp / cal_well).glob(f"*_{ch}*_max.tiff"))
        if f:
            img = load_img(f[0])
            if img is not None:
                vmin, vmax = percentile_range(img)
                ranges[ch] = (vmin, vmax)
                print(f"  {ch:12s}: vmin={vmin:.0f}  vmax={vmax:.0f}  "
                      f"[@{tp_hours(cal_tp):.1f}h, well={cal_well}]")

    # ── side-by-side mode setup ─────────────────────────────────────────────
    compare_well  = args.compare_well
    compare_label = args.compare_label or (compare_well if compare_well else "")
    compare_skip  = set(c.strip() for c in args.compare_skip_channels.split(",") if c.strip())
    main_label    = args.main_label if args.main_label else well
    sbs_dir       = outdir / "frames_sbs" if compare_well else None
    if sbs_dir:
        sbs_dir.mkdir(parents=True, exist_ok=True)
    if compare_skip:
        print(f"Comparison panel will hide channels: {compare_skip}")

    # ── render frames ───────────────────────────────────────────────────────
    print(f"\nRendering {len(tp_dirs)} frames for well {well} ...")
    for fi, tp_dir in enumerate(tp_dirs):
        hours    = tp_hours(tp_dir)
        well_dir = tp_dir / well
        if not well_dir.exists():
            print(f"  [{fi+1:02d}] {hours:.1f}h — well directory missing, skipping")
            continue

        # Main well (right panel / solo)
        main_skip = set(c.strip() for c in args.skip_channels.split(",") if c.strip())
        imgs = {}
        for ch in channels:
            # Try exact match first, then flexible (handles e.g. t_cells_blue_max.tiff)
            f = list(well_dir.glob(f"*_{ch}_max.tiff")) or \
                list(well_dir.glob(f"*_{ch}*_max.tiff"))
            imgs[ch] = load_img(f[0]) if f else None
        rgb_main = make_rgb(imgs, ranges, skip=main_skip,
                            death_scale=args.death_scale, tcell_scale=args.tcell_scale)

        # Solo frame
        fp = frame_dir / f"frame_{fi:04d}.png"
        render_frame(rgb_main, hours, well, fp, dpi=args.dpi)

        # Side-by-side frame (compare well on left, main well on right)
        if compare_well and sbs_dir:
            cmp_dir = tp_dir / compare_well
            imgs_cmp = {}
            for ch in channels:
                f = (list(cmp_dir.glob(f"*_{ch}_max.tiff")) or
                     list(cmp_dir.glob(f"*_{ch}*_max.tiff"))) if cmp_dir.exists() else []
                imgs_cmp[ch] = load_img(f[0]) if f else None
            # same contrast ranges; optionally hide channels (e.g. t_cells for tumour-only)
            rgb_cmp = make_rgb(imgs_cmp, ranges, skip=compare_skip,
                               death_scale=args.death_scale, tcell_scale=args.tcell_scale)
            fp_sbs  = sbs_dir / f"frame_{fi:04d}.png"
            render_sidebyside(rgb_cmp, rgb_main, hours,
                              compare_label, main_label, fp_sbs, dpi=args.dpi)

        print(f"  [{fi+1:02d}] {hours:.1f}h → {fp.name}")

    # ── compile solo video ──────────────────────────────────────────────────
    out_path = outdir / f"{well}_timelapse.mp4"
    make_video(frame_dir, out_path, args.fps)

    # ── compile side-by-side video ──────────────────────────────────────────
    if compare_well and sbs_dir:
        out_sbs = outdir / f"{compare_well}_vs_{well}_sbs.mp4"
        make_video(sbs_dir, out_sbs, args.fps)
        print(f"Side-by-side video → {out_sbs}")


if __name__ == "__main__":
    main()
