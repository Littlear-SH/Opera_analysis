from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import csv

def load_config(path: Path) -> Dict[str, Any]:
    """Load JSON configuration."""
    if not path.exists():
        print(f"Error: Config file not found at {path}")
        sys.exit(1)
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON config: {e}")
        sys.exit(1)

def ensure_dir(path: Path) -> None:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)

def parse_timepoints(summary_path: Path, base_dir: Path) -> List[Dict[str, Any]]:
    """Parse timepoints summary CSV."""
    rows = []
    if not summary_path.exists():
        return rows
    with summary_path.open("r", newline="") as handle:
        for row in csv.DictReader(handle):
            row["output_subdir"] = (base_dir / row["output_subdir"]).resolve()
            row["index"] = int(row["index"])
            row["hours_from_start"] = float(row["hours_from_start"])
            rows.append(row)
    rows.sort(key=lambda r: r["index"])
    return rows

def split_position(name: str) -> Tuple[str, int]:
    """Split position string (e.g. r02c03) into row (r02) and col index (3)."""
    row = name[:3].lower()
    col = name[3:].lower()
    try:
        idx = int(col[1:])
    except ValueError:
        idx = -1
    return row, idx
