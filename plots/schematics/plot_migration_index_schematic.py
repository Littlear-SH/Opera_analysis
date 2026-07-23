#!/usr/bin/env python3
"""
Schematic explaining the Migration Index (MI) calculation.

MI = (D_toward - D_away) / (D_toward + D_away)  ∈ [-1, +1]

Panel A: Well geometry — forward cone (D_toward) and away disk (D_away)
Panel B: Bar comparison D_toward vs D_away, with MI formula
Panel C: MI timecourse showing three interpretations (+1, 0, -1)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Wedge, Circle, FancyArrowPatch
from matplotlib.lines import Line2D
from pathlib import Path

OUTDIR = Path(__file__).parent.parent.parent.parent / "Figure"
OUTDIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

# ── well coordinate system: portrait (original direct geometry) ───────────────
# T cells seed top-right; tumour bottom-left — matches real Opera Phenix layout.
# DIST > plot range, so the away-disk circle is only partially visible; a "+"
# centre marker + radius line make the centre position unambiguous.
IMG_W, IMG_H = 1080, 1782
AR   = IMG_W / IMG_H        # ≈ 0.606
AX_LIM_X = AR
AX_LIM_Y = 1.0

TUMOR_POS    = np.array([-AR * 0.68, -0.70])
TCELL_ORIGIN = np.array([ AR * 0.68,  0.70])
TUMOR_R      = 0.20
DIST         = float(np.linalg.norm(TUMOR_POS - TCELL_ORIGIN))

direction          = TUMOR_POS - TCELL_ORIGIN
center_angle_rad   = np.arctan2(direction[1], direction[0])
center_angle_deg   = np.degrees(center_angle_rad)
half_span_deg      = np.degrees(np.arcsin(TUMOR_R / DIST))
cone_radius        = DIST + TUMOR_R   # to far edge of tumor


def make_figure():
    fig = plt.figure(figsize=(15, 5.5))
    fig.patch.set_facecolor("white")

    ax_well = fig.add_axes([0.01, 0.08, 0.32, 0.84])
    ax_bar  = fig.add_axes([0.40, 0.12, 0.22, 0.76])
    ax_tc   = fig.add_axes([0.70, 0.12, 0.28, 0.76])

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL A — Well geometry
    # ═══════════════════════════════════════════════════════════════════════════
    ax_well.set_xlim(-AX_LIM_X, AX_LIM_X)
    ax_well.set_ylim(-AX_LIM_Y, AX_LIM_Y)
    ax_well.set_aspect("equal")
    ax_well.axis("off")
    ax_well.set_title("A   Well geometry", fontsize=10, fontweight="bold",
                      loc="left", pad=6)

    # ── Away disk: circle of radius = DIST centred at T cell cluster ──────────
    away_disk = Circle(TCELL_ORIGIN, DIST,
                       facecolor="#F4A261", alpha=0.12, zorder=1,
                       edgecolor="#E76F51", linewidth=1.4, linestyle="--")
    ax_well.add_patch(away_disk)

    # ── Forward cone (D_toward) ───────────────────────────────────────────────
    sector = Wedge(TCELL_ORIGIN, cone_radius,
                   center_angle_deg - half_span_deg,
                   center_angle_deg + half_span_deg,
                   facecolor="#1a8cd8", alpha=0.18, zorder=2,
                   edgecolor="#1a8cd8", linewidth=1.4, linestyle="--")
    ax_well.add_patch(sector)

    # ── Tumor (green, bottom-left) ─────────────────────────────────────────────
    tumor_patch = Circle(TUMOR_POS, TUMOR_R,
                         facecolor="#2d9e2d", alpha=0.85, zorder=5)
    ax_well.add_patch(tumor_patch)
    ax_well.text(TUMOR_POS[0], TUMOR_POS[1], "Tumor",
                 ha="center", va="center",
                 fontsize=6.5, color="white", fontweight="bold", zorder=6)

    # ── T cell starting cluster (dashed circle + centre marker) ──────────────
    t0_circle = Circle(TCELL_ORIGIN, 0.14, fill=False,
                       edgecolor="#1a8cd8", lw=1.5, linestyle=":", zorder=4)
    ax_well.add_patch(t0_circle)

    # Excluded zone label (0h cluster, greyed out)
    t0_excl = Circle(TCELL_ORIGIN, 0.14,
                     facecolor="#cccccc", alpha=0.35, zorder=3)
    ax_well.add_patch(t0_excl)

    # "+" crosshair at disk centre — makes the centre unambiguous
    ax_well.plot(*TCELL_ORIGIN, marker="+", ms=10, mew=1.8,
                 color="#E76F51", zorder=10)

    ax_well.text(TCELL_ORIGIN[0] - 0.04, TCELL_ORIGIN[1] + 0.20,
                 "T cell cluster\n(t = 0h, excluded)", ha="center", va="bottom",
                 fontsize=6, color="#1a8cd8", fontweight="bold", zorder=7)

    # ── Scatter T cells: some in cone, some outside ────────────────────────────
    # Inside cone (migrating toward tumor)
    n_in = 14
    prog = rng.uniform(0.1, 0.88, n_in)
    jitter_perp = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    cx_in = TCELL_ORIGIN[0] + prog * direction[0] + rng.normal(0, 0.04, n_in) * jitter_perp[0]
    cy_in = TCELL_ORIGIN[1] + prog * direction[1] + rng.normal(0, 0.04, n_in) * jitter_perp[1]
    ax_well.scatter(cx_in, cy_in, s=20, color="#1a8cd8",
                    edgecolors="white", linewidths=0.4, zorder=8)

    # Outside cone but inside disk (away region)
    perp = jitter_perp
    n_out = 16
    for sign in [1, -1]:
        n_h = n_out // 2
        pr  = rng.uniform(0.05, 0.75, n_h)
        po  = sign * rng.uniform(0.20, 0.55, n_h)
        ox  = TCELL_ORIGIN[0] + pr * direction[0] + po * perp[0] + rng.normal(0, 0.03, n_h)
        oy  = TCELL_ORIGIN[1] + pr * direction[1] + po * perp[1] + rng.normal(0, 0.03, n_h)
        # Keep within away disk and axes bounds
        dist_from_origin = np.sqrt((ox - TCELL_ORIGIN[0])**2 + (oy - TCELL_ORIGIN[1])**2)
        mask = (dist_from_origin < DIST) & (np.abs(ox) < AX_LIM_X * 0.95) & (np.abs(oy) < AX_LIM_Y * 0.95)
        ax_well.scatter(ox[mask], oy[mask], s=20, color="#1a8cd8",
                        edgecolors="white", linewidths=0.4, zorder=8, alpha=0.55)

    # ── Labels ────────────────────────────────────────────────────────────────
    # D_toward label inside cone
    mid_vec = direction / np.linalg.norm(direction)
    lbl_pt  = TCELL_ORIGIN + mid_vec * cone_radius * 0.45
    ax_well.text(lbl_pt[0] + 0.04, lbl_pt[1] + 0.06,
                 "D_toward\n(forward cone)", ha="left", va="center",
                 fontsize=6.5, color="#1269a8", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white",
                           alpha=0.85, ec="#1a8cd8", lw=0.8), zorder=9)

    # D_away label — place to the side of the T cell cluster (away region)
    ax_well.text(-AX_LIM_X + 0.04, 0.70,
                 "D_away\n(disk − cone)", ha="left", va="center",
                 fontsize=6.5, color="#c05020", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white",
                           alpha=0.85, ec="#E76F51", lw=0.8), zorder=9)

    # Radius line: dotted line from T cell centre to tumour centre
    ax_well.annotate("", xy=TUMOR_POS, xytext=TCELL_ORIGIN,
                     arrowprops=dict(arrowstyle="-", color="#888",
                                     linestyle="dotted", lw=1.0),
                     zorder=3)
    mid = (TCELL_ORIGIN + TUMOR_POS) / 2
    ax_well.text(mid[0] + 0.04, mid[1] + 0.05, "r = dist\n(T→tumor)", fontsize=5.5,
                 color="#888", ha="left", va="center", zorder=9)

    # Excluded zone annotation
    ax_well.text(TUMOR_POS[0] + 0.23, TUMOR_POS[1] + 0.08,
                 "Excluded\n(tumor mask)", fontsize=5.5, color="#2d9e2d",
                 ha="left", va="center", zorder=9)

    # Legend
    handles = [
        mpatches.Patch(facecolor="#1a8cd8", alpha=0.4, label="D_toward (cone)"),
        mpatches.Patch(facecolor="#F4A261", alpha=0.4, label="D_away disk"),
        mpatches.Patch(facecolor="#cccccc", alpha=0.6, label="Excluded region"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1a8cd8",
               markersize=6, label="T cell"),
    ]
    ax_well.legend(handles=handles, fontsize=6.5, loc="lower right",
                   frameon=True, framealpha=0.88, edgecolor="#ccc",
                   ncol=2, columnspacing=0.8)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL B — D_toward vs D_away bar + formula
    # ═══════════════════════════════════════════════════════════════════════════
    ax_bar.set_title("B   MI calculation", fontsize=10, fontweight="bold",
                     loc="left", pad=6)

    # Three example scenarios
    scenarios = [
        ("Directed\nmigration\n(MI > 0)", 0.70, 0.20, "#2196F3"),
        ("Random\ndistribution\n(MI ≈ 0)",  0.45, 0.45, "#9C27B0"),
        ("Away from\ntumor\n(MI < 0)",      0.15, 0.65, "#FF5722"),
    ]
    x = np.arange(len(scenarios))
    w = 0.32

    for i, (lbl, dt, da, clr) in enumerate(scenarios):
        mi = (dt - da) / (dt + da)
        # D_toward bar
        ax_bar.bar(x[i] - w/2, dt, w, color="#1a8cd8", alpha=0.80,
                   edgecolor="white", linewidth=0.5)
        # D_away bar
        ax_bar.bar(x[i] + w/2, da, w, color="#E76F51", alpha=0.80,
                   edgecolor="white", linewidth=0.5)
        # MI value annotation
        sign_str = f"+{mi:.2f}" if mi > 0 else f"{mi:.2f}"
        y_annot = max(dt, da) + 0.04
        ax_bar.text(x[i], y_annot, f"MI = {sign_str}",
                    ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color=clr)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([s[0] for s in scenarios], fontsize=7.5)
    ax_bar.set_ylabel("Density (a.u.)", fontsize=8)
    ax_bar.set_ylim(0, 1.0)
    ax_bar.tick_params(labelsize=7)
    ax_bar.spines[["top", "right"]].set_visible(False)

    # Formula box
    formula_txt = (
        r"$\mathrm{MI} = \dfrac{D_{\mathrm{toward}} - D_{\mathrm{away}}}"
        r"{D_{\mathrm{toward}} + D_{\mathrm{away}}}$"
        "\n\n"
        r"$\in [-1,\ +1]$"
    )
    ax_bar.text(0.50, -0.22, formula_txt,
                transform=ax_bar.transAxes,
                ha="center", va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.5", fc="#f8f8f8",
                          ec="#aaa", lw=0.8))

    # Legend for bar colours
    bar_handles = [
        mpatches.Patch(facecolor="#1a8cd8", alpha=0.8, label="D_toward"),
        mpatches.Patch(facecolor="#E76F51", alpha=0.8, label="D_away"),
    ]
    ax_bar.legend(handles=bar_handles, fontsize=7, loc="upper right",
                  frameon=False)

    # ═══════════════════════════════════════════════════════════════════════════
    # PANEL C — MI timecourse (simulated)
    # ═══════════════════════════════════════════════════════════════════════════
    ax_tc.set_title("C   MI over time", fontsize=10, fontweight="bold",
                    loc="left", pad=6)

    t = np.array([0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48], dtype=float)

    # Directed: rises to +0.2
    mi_pos = 0.22 * (1 - np.exp(-t / 18)) - 0.10 * np.exp(-t / 5)
    mi_pos = np.clip(mi_pos, -0.5, 0.5)

    # Random: stays near 0
    mi_zero = 0.03 * np.sin(t / 8) + rng.normal(0, 0.01, len(t))

    # Away: dips below 0
    mi_neg = -0.18 * (1 - np.exp(-t / 15)) + 0.05 * np.exp(-t / 4)
    mi_neg = np.clip(mi_neg, -0.5, 0.5)

    ax_tc.plot(t, mi_pos,  color="#2196F3", lw=2.2, marker="o", ms=4,
               label="Directed migration")
    ax_tc.plot(t, mi_zero, color="#9C27B0", lw=1.6, marker="s", ms=4,
               linestyle="--", label="Random")
    ax_tc.plot(t, mi_neg,  color="#FF5722", lw=1.6, marker="^", ms=4,
               linestyle=":", label="Away from tumor")

    ax_tc.axhline(0, color="#999", lw=0.9, ls="--", zorder=0)
    ax_tc.fill_between(t, 0, mi_pos, where=mi_pos > 0,
                       color="#2196F3", alpha=0.08)
    ax_tc.fill_between(t, mi_neg, 0, where=mi_neg < 0,
                       color="#FF5722", alpha=0.08)

    # Region labels
    ax_tc.text(46, 0.12, "toward\ntumor", ha="right", va="center",
               fontsize=7, color="#2196F3")
    ax_tc.text(46, -0.12, "away from\ntumor", ha="right", va="center",
               fontsize=7, color="#FF5722")

    ax_tc.set_xlim(-2, 50)
    ax_tc.set_ylim(-0.35, 0.35)
    ax_tc.set_xlabel("Time (h)", fontsize=9)
    ax_tc.set_ylabel("Migration Index", fontsize=9)
    ax_tc.tick_params(labelsize=8)
    ax_tc.spines[["top", "right"]].set_visible(False)
    ax_tc.legend(fontsize=7.5, frameon=False, loc="upper left")

    # ── Overall title ─────────────────────────────────────────────────────────
    fig.text(0.5, 0.99,
             "Migration Index (MI) — Calculation Schematic",
             ha="center", va="top", fontsize=11, fontweight="bold")

    for ext in ("pdf", "png"):
        p = OUTDIR / f"migration_index_schematic.{ext}"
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
