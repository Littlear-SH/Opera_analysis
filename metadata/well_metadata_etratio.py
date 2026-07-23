#!/usr/bin/env python3
"""
Well-level metadata for 260717 BLMgp100 ET ratio SH.

The plate is a 2-D design that a single row_group label cannot capture, so
condition is derived from (row, column):

    Rows      r02, r03 : tumour BLM-gp100 + MOCK  T cells
              r04, r05 : tumour BLM-gp100 + gp100-NFAT (TCR) T cells

    Columns   c02,c03  : 10k T,  1.0k tumour,  E:T 10:1
              c04,c05  : 10k T, ~0.67k tumour, E:T 15:1
              c06,c07  : 10k T,  0.5k tumour,  E:T 20:1
              c08,c09  : 10k T,  NO tumour     (only-T-cell control)
              c10,c11  : 20k T,  1.0k tumour,  E:T 20:1

Notes
-----
* only-T-cell wells (c08/c09) have no tumour — their tumour_area / death
  metrics are mask false positives and must be excluded from tumour analysis.
* Every metrics CSV keeps ``position``; ``annotate(df)`` merges this metadata
  in without re-processing images.

Usage
-----
    from well_metadata import annotate
    df = annotate(pd.read_csv("analysis_output/tumor_death_metrics.csv"))
"""
from __future__ import annotations
import pandas as pd

# ── row → T-cell type ─────────────────────────────────────────────────────────
ROW_TCELL = {
    "r02": "mock", "r03": "mock",
    "r04": "tcr",  "r05": "tcr",
}
TCELL_LABEL = {"mock": "Mock T", "tcr": "gp100-NFAT (TCR)"}

# ── column → condition ────────────────────────────────────────────────────────
# et_ratio is None for the only-T-cell control (no tumour)
COL_COND = {
    "c02": dict(t_cells=10000, tumor=1000,  et_ratio=10.0, has_tumor=True,  cond="E:T 10:1"),
    "c03": dict(t_cells=10000, tumor=1000,  et_ratio=10.0, has_tumor=True,  cond="E:T 10:1"),
    "c04": dict(t_cells=10000, tumor=667,   et_ratio=15.0, has_tumor=True,  cond="E:T 15:1"),
    "c05": dict(t_cells=10000, tumor=667,   et_ratio=15.0, has_tumor=True,  cond="E:T 15:1"),
    "c06": dict(t_cells=10000, tumor=500,   et_ratio=20.0, has_tumor=True,  cond="E:T 20:1"),
    "c07": dict(t_cells=10000, tumor=500,   et_ratio=20.0, has_tumor=True,  cond="E:T 20:1"),
    "c08": dict(t_cells=10000, tumor=0,     et_ratio=None, has_tumor=False, cond="only T"),
    "c09": dict(t_cells=10000, tumor=0,     et_ratio=None, has_tumor=False, cond="only T"),
    "c10": dict(t_cells=20000, tumor=1000,  et_ratio=20.0, has_tumor=True,  cond="E:T 20:1 (20k)"),
    "c11": dict(t_cells=20000, tumor=1000,  et_ratio=20.0, has_tumor=True,  cond="E:T 20:1 (20k)"),
}


def well_row(position: str) -> str:
    return position[:3]


def well_col(position: str) -> str:
    return position[3:]


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add tcell_type / condition / et_ratio / tumor / has_tumor columns."""
    df = df.copy()
    row = df["position"].str[:3]
    col = df["position"].str[3:]
    df["tcell_type"]  = row.map(ROW_TCELL)
    df["tcell_label"] = df["tcell_type"].map(TCELL_LABEL)
    for key in ("t_cells", "tumor", "et_ratio", "has_tumor", "cond"):
        df[key if key != "cond" else "condition"] = col.map(
            lambda c: COL_COND.get(c, {}).get(key)
        )
    # Combined group label, e.g. "TCR · E:T 10:1"
    df["group"] = df["tcell_type"].str.upper() + " · " + df["condition"].astype(str)
    return df


if __name__ == "__main__":
    import sys
    from pathlib import Path
    A = Path(__file__).parent / "analysis_output"
    df = annotate(pd.read_csv(A / "tumor_death_metrics.csv"))
    print("Wells per group:")
    print(df.drop_duplicates("position").groupby(
        ["tcell_type", "condition"]).size().to_string())
