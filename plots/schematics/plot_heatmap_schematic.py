#!/usr/bin/env python3
"""Schematic diagram explaining the spatiotemporal T-cell density heatmap calculation."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Wedge, Circle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

OUTDIR = Path(__file__).parent.parent.parent.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

# ── colour map (same as heatmap) ─────────────────────────────────────────────
CMAP = plt.get_cmap("YlOrRd")

def make_figure():
    fig = plt.figure(figsize=(14, 5.5))
    fig.patch.set_facecolor("white")

    # ── Layout: 3 panels ─────────────────────────────────────────────────────
    # Panel A: well view with rings
    # Panel B: arrow + bar chart (density per ring)
    # Panel C: resulting heatmap column stacked over time
    # Image aspect ratio: W/H = 1080/1782 ≈ 0.606  (portrait, taller than wide)
    IMG_W, IMG_H = 1080, 1782
    AR = IMG_W / IMG_H   # ≈ 0.606

    ax_well  = fig.add_axes([0.02, 0.08, 0.28, 0.84])
    ax_bar   = fig.add_axes([0.38, 0.15, 0.18, 0.70])
    ax_heat  = fig.add_axes([0.65, 0.15, 0.30, 0.70])

    # ─── Panel A: Well schematic ──────────────────────────────────────────────
    # Coordinate system matches image: x ∈ [-AR, AR], y ∈ [-1, 1]
    ax_well.set_xlim(-AR, AR)
    ax_well.set_ylim(-1, 1)
    ax_well.set_aspect("equal")
    ax_well.axis("off")
    ax_well.set_title("A   Single timepoint", fontsize=10, fontweight="bold",
                       loc="left", pad=6)

    # ── Actual geometry: tumor bottom-left, T cells start top-right ──────────
    TUMOR_POS    = np.array([-AR * 0.70, -0.72])   # bottom-left
    TCELL_ORIGIN = np.array([ AR * 0.70,  0.72])   # top-right


    # Tumor spheroid (green blob, bottom-left)
    tumor = Circle(TUMOR_POS, 0.22, color="#2d9e2d", alpha=0.85, zorder=4)
    ax_well.add_patch(tumor)
    ax_well.text(TUMOR_POS[0], TUMOR_POS[1], "Tumor\nspheroid",
                ha="center", va="center",
                fontsize=6.5, color="white", fontweight="bold", zorder=5)

    # Concentric distance rings centred on tumor
    ring_radii = [0.30, 0.50, 0.70, 0.90, 1.10]
    ring_colors = CMAP(np.linspace(0.85, 0.15, len(ring_radii)))  # far=light, near=dark
    for i, (r, rc) in enumerate(zip(ring_radii, ring_colors)):
        ring = Circle(TUMOR_POS, r, fill=False, edgecolor=rc,
                      linewidth=1.5, linestyle="--", zorder=2, alpha=0.75)
        ax_well.add_patch(ring)
        # Shade the annulus
        inner = ring_radii[i-1] if i > 0 else 0.22
        ann = Wedge(TUMOR_POS, r, 0, 360, width=r - inner,
                    color=rc, alpha=0.10, zorder=1)
        ax_well.add_patch(ann)

    diag = np.array([1, 1]) / np.sqrt(2)

    diag_norm = diag  # already unit vector

    # Bin labels — horizontal row near bottom of panel, plain text only
    label_y = -0.90
    n_bins = len(ring_radii)
    x_positions = np.linspace(-AR * 0.75, AR * 0.75, n_bins)
    for i, xp in enumerate(x_positions):
        ax_well.text(xp, label_y, f"bin {i+1}", fontsize=6,
                    color="#444", ha="center", va="center", zorder=7)

    # ── Sector cone: apex at T cell origin, edges tangent to tumor boundary ──
    TUMOR_RADIUS = 0.22   # matches the Circle radius used above
    direction = TUMOR_POS - TCELL_ORIGIN
    d = np.linalg.norm(direction)
    center_angle_rad = np.arctan2(direction[1], direction[0])
    center_angle_deg = np.degrees(center_angle_rad)
    # True tangent half-angle: arcsin(tumor_radius / distance)
    half_span = np.degrees(np.arcsin(TUMOR_RADIUS / d))
    # Extend sector to just past the far edge of tumor
    cone_radius = d + TUMOR_RADIUS

    sector = Wedge(TCELL_ORIGIN, cone_radius,
                   center_angle_deg - half_span,
                   center_angle_deg + half_span,
                   facecolor="#1a8cd8", alpha=0.12, zorder=2,
                   edgecolor="#1a8cd8", linewidth=1.2, linestyle="--")
    ax_well.add_patch(sector)

    # Label: "Between zone"
    mid_cone = TCELL_ORIGIN + (direction / np.linalg.norm(direction)) * cone_radius * 0.45
    ax_well.text(mid_cone[0] + 0.18, mid_cone[1],
                "Between\nzone\n(D_toward)", ha="left", va="center",
                fontsize=6, color="#1269a8", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="#1a8cd8", lw=0.8))

    # Label: "Outside zone"
    ax_well.text(-AR * 0.90, 0.60, "Outside zone\n(D_away)",
                ha="left", va="center", fontsize=6, color="#888",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, ec="#aaa", lw=0.8))

    # T cell starting cluster (top-right, dashed circle)
    t0_circle = Circle(TCELL_ORIGIN, 0.18, fill=False,
                       edgecolor="#1a8cd8", lw=1.5, linestyle=":", zorder=3)
    ax_well.add_patch(t0_circle)
    ax_well.text(TCELL_ORIGIN[0], TCELL_ORIGIN[1] + 0.22,
                "T cells\n(t = 0h)", ha="center", va="bottom",
                fontsize=6.5, color="#1a8cd8", fontweight="bold")

    # T cells: mostly near starting region, some migrated toward tumor
    n_start = 30
    a_start = rng.uniform(0, 2*np.pi, n_start)
    r_start = rng.uniform(0, 0.18, n_start)
    cx_s = TCELL_ORIGIN[0] + r_start * np.cos(a_start)
    cy_s = TCELL_ORIGIN[1] + r_start * np.sin(a_start)

    # A few T cells migrating toward tumor along diagonal
    n_mig = 12
    progress = rng.uniform(0.15, 0.85, n_mig)
    cx_m = TCELL_ORIGIN[0] + progress * (TUMOR_POS[0] - TCELL_ORIGIN[0]) \
           + rng.normal(0, 0.05, n_mig)
    cy_m = TCELL_ORIGIN[1] + progress * (TUMOR_POS[1] - TCELL_ORIGIN[1]) \
           + rng.normal(0, 0.05, n_mig)

    ax_well.scatter(cx_s, cy_s, s=18, color="#1a8cd8", zorder=8,
                    edgecolors="white", linewidths=0.4)
    ax_well.scatter(cx_m, cy_m, s=18, color="#1a8cd8", zorder=8,
                    edgecolors="white", linewidths=0.4)

    # T cells outside the sector (D_away zone) — scattered on flanks
    n_outside = 18
    # Place in regions perpendicular to the cone direction
    perp = np.array([-diag[1], diag[0]])   # perpendicular to diagonal
    for sign in [1, -1]:
        n_half = n_outside // 2
        offsets = rng.uniform(0.1, 0.7, n_half)
        perp_offsets = sign * rng.uniform(0.25, 0.70, n_half)
        ox = TCELL_ORIGIN[0] + offsets * (TUMOR_POS[0]-TCELL_ORIGIN[0]) \
             + perp_offsets * perp[0] + rng.normal(0, 0.04, n_half)
        oy = TCELL_ORIGIN[1] + offsets * (TUMOR_POS[1]-TCELL_ORIGIN[1]) \
             + perp_offsets * perp[1] + rng.normal(0, 0.04, n_half)
        # Keep within panel bounds
        mask = (np.abs(ox) < AR * 0.95) & (np.abs(oy) < 0.85)
        ax_well.scatter(ox[mask], oy[mask], s=18, color="#1a8cd8", zorder=8,
                        edgecolors="white", linewidths=0.4)


    # Legend
    ax_well.scatter([], [], s=18, color="#1a8cd8", label="T cell")
    ax_well.scatter([], [], s=60, color="#2d9e2d", marker="o", label="Tumor")
    ax_well.legend(fontsize=7, loc="upper left", frameon=True,
                   framealpha=0.85, edgecolor="#ccc")

    # ─── Panel B: D_toward density per ring (bin 5 top → bin 1 bottom) ─────────
    ax_bar.set_title("B   D_toward density\n    per bin", fontsize=10,
                     fontweight="bold", loc="left", pad=6)

    # Simulated density values inside D_toward sector, higher near tumor (bin 1)
    densities = np.array([0.82, 0.61, 0.38, 0.22, 0.10])   # bin1→bin5
    # barh: first entry = bottom, last = top → use natural order for bin1 bottom, bin5 top
    bin_labels = [f"bin {i+1}" for i in range(len(densities))]
    bars = ax_bar.barh(bin_labels, densities,
                       color=[CMAP(v) for v in densities],
                       edgecolor="#888", linewidth=0.5)
    ax_bar.set_xlabel("Norm. density\n(inside D_toward)", fontsize=7.5)
    ax_bar.set_xlim(0, 1.05)
    ax_bar.tick_params(labelsize=7)
    ax_bar.spines[["top","right"]].set_visible(False)
    ax_bar.axvline(0, color="#888", lw=0.5)

    # Annotation
    ax_bar.text(0.5, -0.14, "→ one column\nin heatmap",
                ha="center", va="top", fontsize=7.5, color="#333",
                transform=ax_bar.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0f0", ec="#ccc"))

    # ─── Panel C: heatmap (time × distance) ──────────────────────────────────
    ax_heat.set_title("C   Stacked over time → heatmap", fontsize=10,
                      fontweight="bold", loc="left", pad=6)

    # Simulate 14 timepoints: T cells accumulate near tumor over time
    n_tp = 14
    hour_labels = ["4","8","12","16","20","24","28","32","36","40","44","48","72","96"]
    mat = np.zeros((5, n_tp))
    for t in range(n_tp):
        progress = t / (n_tp - 1)
        center = 4 - progress * 3.5   # starts far (bin 4), moves near (bin 0)
        for b in range(5):
            mat[b, t] = np.exp(-0.5 * ((b - center) / 1.2) ** 2)
    # Normalize rows
    mat = mat / mat.max(axis=1, keepdims=True)
    # Flip so row 0 = bin 5 (far, top) and row 4 = bin 1 (near, bottom)
    mat = mat[::-1, :]

    # Use proportional x-axis (equal-width cells for schematic clarity)
    im = ax_heat.imshow(mat, aspect="auto", cmap="YlOrRd",
                        vmin=0, vmax=1, origin="upper",
                        extent=[-0.5, n_tp - 0.5, 4.5, -0.5])

    ax_heat.set_xticks(range(n_tp))
    ax_heat.set_xticklabels(hour_labels, fontsize=7, rotation=45, ha="right")
    # y-axis: origin="upper" means row 0 = top = bin 1 (near). Relabel so top=bin5, bottom=bin1
    ax_heat.set_yticks(range(5))
    ax_heat.set_yticklabels(["bin 5 (far)", "bin 4", "bin 3", "bin 2", "bin 1 (near)"],
                             fontsize=7)
    ax_heat.set_xlabel("Time (h)", fontsize=8)
    ax_heat.set_ylabel("Distance from tumor", fontsize=8)

    # Arrow showing T cells moving closer to tumor over time
    ax_heat.annotate("T cells\nmigrate inward →",
                     xy=(10, 0.3), fontsize=6.5, color="white",
                     fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", fc="#333", alpha=0.6))

    plt.colorbar(im, ax=ax_heat, label="Norm. density", shrink=0.85,
                 aspect=15)

    # ─── Overall title ────────────────────────────────────────────────────────
    fig.text(0.5, 0.97,
             "Spatiotemporal T-cell Density Heatmap — Calculation Schematic",
             ha="center", va="top", fontsize=11, fontweight="bold")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"heatmap_schematic.{ext}"
        fig.savefig(p, dpi=180 if ext == "png" else 150,
                    bbox_inches="tight", facecolor="white")
        print(f"Saved {p}")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    if args.output_dir:
        OUTDIR = Path(args.output_dir)
        OUTDIR.mkdir(parents=True, exist_ok=True)
    make_figure()
    print("Done.")
