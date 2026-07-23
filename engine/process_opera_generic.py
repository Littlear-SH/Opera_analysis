#!/usr/bin/env python3

"""
Generic Pipeline to stitch Opera confocal stacks, generate max projections, 
and export channel-specific outputs.
Configurable via JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Set
import xml.etree.ElementTree as ET

import numpy as np
import tifffile
from utils import load_config



FILE_PATTERN = re.compile(
    r"^(r\d{2}c\d{2})(f\d{2})p(\d{2})-ch(\d{2})t(\d{2})\.tiff$", re.IGNORECASE
)
POSITION_PATTERN = re.compile(r"^r\d{2}c\d{2}$", re.IGNORECASE)
TIMEPOINT_DIR_PATTERN = re.compile(r"^(\d+)(?:p(\d+))?h$", re.IGNORECASE)


@dataclass
class Measurement:
    guid: str
    name: str
    iso_time: str
    hours_from_start: float


class OperaProcessor:
    def __init__(self, config_path: Path):
        self.config = load_config(config_path)
        self.channel_labels = self.config.get("channel_labels", {})

        self.channel_labels_0h = self.config.get("channel_labels_0h", {})
        self.row_groups = self.config.get("row_groups", {})
        self.row_t_cell_types = self.config.get("row_t_cell_types", {})
        
        # Parse position selection into a set for fast lookup
        self.position_selection: Dict[str, Set[str]] = {}
        raw_selection = self.config.get("position_selection", {})
        for row, cols in raw_selection.items():
            if isinstance(cols, list):
                self.position_selection[row] = set(cols)
            else:
                self.position_selection[row] = set()

    def parse_measurements(self, meta_path: Path) -> List[Measurement]:
        text = meta_path.read_text()
        start = text.index("[")
        end = text.rindex("]") + 1
        entries = json.loads(text[start:end])
        measurements = [
            entry for entry in entries if entry.get("OBJECTTYPE") == "MEASUREMENT"
        ]
        if not measurements:
            return []
            
        measurements.sort(key=lambda entry: entry["DATE"])

        def _parse_dt(s: str) -> datetime:
            # Pad fractional seconds to exactly 3 digits so fromisoformat accepts it
            s = re.sub(
                r"\.(\d+)(Z|[+-])",
                lambda m: "." + m.group(1).ljust(3, "0")[:3] + m.group(2),
                s,
            )
            return datetime.fromisoformat(s.replace("Z", "+00:00"))

        base_time = _parse_dt(measurements[0]["DATE"])
        selected: List[Measurement] = []
        for entry in measurements:
            current = _parse_dt(entry["DATE"])
            hours = (current - base_time).total_seconds() / 3600.0
            selected.append(
                Measurement(
                    guid=entry["GUID"],
                    name=entry["NAME"],
                    iso_time=current.isoformat(),
                    hours_from_start=hours,
                )
            )
        return selected

    def discover_manual_measurements(self, hs_dir: Path) -> List[Measurement]:
        measurements: List[Measurement] = []
        if not hs_dir.exists():
            return []
            
        # Store raw measurements to calculate hours_from_start later
        raw_measurements: List[Measurement] = []

        for p in sorted(hs_dir.iterdir()):
            if not p.is_dir():
                continue
            
            kw_files = list(p.glob("*.kw.txt"))
            if kw_files:
                print(f"DEBUG: Found kw file in {p.name}: {kw_files[0].name}")
                try:
                    with open(kw_files[0], 'r') as f:
                        content = f.read()
                    
                    found_date = None
                    # Try simple regex for DATE field in JSON
                    date_match = re.search(r'"DATE"\s*:\s*"([^"]+)"', content)
                    if date_match:
                         found_date = date_match.group(1)
                    else:
                        # Try Timestamp line at bottom
                        ts_match = re.search(r'^Timestamp\s+(.+)$', content, re.MULTILINE)
                        if ts_match:
                            found_date = ts_match.group(1)
                    
                    print(f"DEBUG: Extracted DATE: {found_date}")

                    if found_date:
                         # Get name if possible
                         name = "Unknown"
                         name_match = re.search(r'"NAME"\s*:\s*"([^"]+)"', content)
                         if name_match: name = name_match.group(1)

                         raw_measurements.append(Measurement(
                            guid=p.name,
                            name=name,
                            iso_time=found_date,
                            hours_from_start=0.0 # Placeholder
                        ))
                         print(f"DEBUG: Added measurement from kw.txt: {p.name}")
                         continue
                except Exception as e:
                    print(f"Failed to parse kw.txt in {p.name}: {e}")

            # 2. Fallback to Index.xml (if present, though not fully implemented here)
            # This part of the logic was not fully provided in the user's snippet,
            # but would typically involve parsing Index.xml for time information.
            # For now, we'll skip it as the user's prompt focused on kw.txt and the original folder naming.
            idx_path = p / "Index.xml"
            if idx_path.exists():
                try:
                    # Placeholder for Index.xml parsing if needed
                    # For example, if it contains a DATE or ACQUISITION_DATE field
                    pass
                except Exception as e:
                    print(f"Failed to parse Index.xml in {p.name}: {e}")

            # 3. Fallback to original folder naming convention
            match = TIMEPOINT_DIR_PATTERN.match(p.name.lower())
            if match:
                integral = int(match.group(1))
                fractional = match.group(2)
                if fractional:
                    hours = float(f"{integral}.{fractional}")
                else:
                    hours = float(integral)
                raw_measurements.append(
                    Measurement(
                        guid=p.name,
                        name=p.name,
                        iso_time="manual", # Indicates time derived from folder name
                        hours_from_start=hours,
                    )
                )
        
        if not raw_measurements:
            return []

        # Sort by iso_time if available, otherwise by hours_from_start (for manual)
        # This ensures a consistent base_time calculation
        raw_measurements.sort(key=lambda m: m.iso_time if m.iso_time != "manual" else f"manual_{m.hours_from_start:0.2f}")

        def _fix_iso(s: str) -> datetime:
            """Parse ISO datetime string, truncating fractional seconds to 6 digits."""
            s = re.sub(r"\.(\d+)(Z|[+-])", lambda m: "." + m.group(1)[:6] + m.group(2), s)
            return datetime.fromisoformat(s.replace("Z", "+00:00"))

        # Determine base_time for calculating hours_from_start
        base_time: Optional[datetime] = None
        for m in raw_measurements:
            if m.iso_time != "manual":
                base_time = _fix_iso(m.iso_time)
                break
        
        # If no ISO time found, use the earliest "manual" hours_from_start as a reference
        if base_time is None and raw_measurements:
            base_time_hours = min(m.hours_from_start for m in raw_measurements if m.iso_time == "manual")
            # Create a dummy base_time for calculation, e.g., epoch + base_time_hours
            base_time = datetime(1970, 1, 1, 0, 0, 0, tzinfo=datetime.now().astimezone().tzinfo) # Use local timezone
            base_time -= timedelta(hours=base_time_hours)


        # Recalculate hours_from_start relative to the determined base_time
        for m in raw_measurements:
            if m.iso_time != "manual":
                current_time = _fix_iso(m.iso_time)
                if base_time:
                    m.hours_from_start = (current_time - base_time).total_seconds() / 3600.0
            # If iso_time is "manual", hours_from_start is already set from folder name,
            # and if base_time was derived from another manual entry, it's already relative.
            # If base_time was from an ISO time, then manual entries will be relative to that.
            # This logic might need refinement based on exact desired behavior for mixed sources.
            # For simplicity, if base_time is from ISO, manual entries are relative to that.
            elif base_time and m.iso_time == "manual":
                # This case is tricky. If base_time is an actual datetime, and m.hours_from_start
                # is from a folder name, we can't directly relate them without a reference date for the folder.
                # For now, we'll keep the folder-derived hours as is, assuming they are already relative
                # or that the primary time source (kw.txt/Index.xml) will provide the base.
                pass # Keep existing hours_from_start for manual entries if base_time is from ISO.

        # Final sort by hours_from_start
        measurements = sorted(raw_measurements, key=lambda m: m.hours_from_start)
        return measurements

    def select_timepoints(self, measurements: List[Measurement], demo_mode: bool = False) -> List[Measurement]:
        if not measurements:
            return []

        if demo_mode:
            # Find closest to 12h as a demo
            closest = min(measurements, key=lambda m: abs(m.hours_from_start - 12.0))
            print(f"Demo mode: Selected closest timepoint to 12h: {closest.hours_from_start:.2f}h ({closest.name})")
            return [closest]

        # Use all discovered timepoints (generic behavior)
        # You can add filtering logic here if needed
        return measurements

    def stitch_vertical(
        self,
        top: np.ndarray,
        bottom: np.ndarray,
        overlap_fraction: float,
        overlap_pixels: Optional[int] = None,
        target_height: Optional[int] = None,
    ) -> np.ndarray:
        if top.shape != bottom.shape:
            raise ValueError(f"Field size mismatch: {top.shape} vs {bottom.shape}")
        height, width = top.shape
        
        if overlap_pixels is not None:
            overlap_px = int(overlap_pixels)
        else:
            overlap_px = int(round(height * overlap_fraction))
        
        overlap_px = max(0, min(overlap_px, height))
        
        if target_height is not None:
            calculated_overlap = 2 * height - target_height
            if calculated_overlap < 0:
                 print(f"Warning: Target height {target_height} requires negative overlap {calculated_overlap}. Clamping to 0.")
                 calculated_overlap = 0
            overlap_px = calculated_overlap

        stitched_height = height * 2 - overlap_px
        stitched = np.zeros((stitched_height, width), dtype=top.dtype)
        stitched[:height, :] = top
        if overlap_px > 0:
            overlap_start = height - overlap_px
            stitched[overlap_start:height, :] = np.maximum(
                stitched[overlap_start:height, :],
                bottom[:overlap_px, :],
            )
            stitched[height:, :] = bottom[overlap_px:, :]
        else:
            stitched[height:, :] = bottom
        return stitched

    def collect_plane_files(self, position_dir: Path) -> Dict[Tuple[str, str], Dict[int, Path]]:
        mapping: Dict[Tuple[str, str], Dict[int, Path]] = {}
        for path in position_dir.glob("*.tiff"):
            match = FILE_PATTERN.match(path.name)
            if not match:
                continue
            _, field, plane, channel, time_idx = match.groups()
            if field not in {"f01", "f02"} or time_idx != "01":
                continue
            mapping.setdefault((field, channel), {})[int(plane)] = path
        return mapping

    def infer_overlap_fraction(self, measurement_dir: Path) -> Optional[float]:
        index_dir = measurement_dir / "index"
        xml_files = sorted(index_dir.glob("*.xml"))
        if not xml_files:
            return None
        xml_path = xml_files[0]
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            if "}" in root.tag:
                namespace = root.tag.split("}", 1)[0].strip("{")
                ns = {"h": namespace}
            else:
                ns = {"h": ""}
            
            def find_first(path: str) -> Optional[str]:
                elem = root.find(path, ns)
                return elem.text if elem is not None else None
                
            image_size_y_text = find_first(".//h:ImageSizeY")
            resolution_y_text = find_first(".//h:ImageResolutionY")
            if image_size_y_text is None or resolution_y_text is None:
                return None
            image_size_y = int(float(image_size_y_text))
            resolution_y = float(resolution_y_text)
            
            field_positions: Dict[str, float] = {}
            for image_elem in root.findall(".//h:Image", ns):
                field_id_elem = image_elem.find("h:FieldID", ns)
                pos_y_elem = image_elem.find("h:PositionY", ns)
                if field_id_elem is not None and pos_y_elem is not None:
                    field_id = field_id_elem.text
                    if field_id not in field_positions:
                        field_positions[field_id] = float(pos_y_elem.text)
            
            pos1 = field_positions.get("1")
            pos2 = field_positions.get("2")
            if pos1 is None or pos2 is None:
                return None
            delta_m = abs(pos2 - pos1)
            delta_px = delta_m / resolution_y
            overlap_px = max(image_size_y - delta_px, 0)
            return overlap_px / image_size_y
        except Exception as e:
            print(f"Warning: Failed to parse XML for overlap: {e}")
            return None

    def annotate_position(self, position_name: str) -> Dict[str, Optional[str]]:
        # This is a specialized function that might need customization per experiment.
        # Here we use the loaded config for basic mapping.
        row_code = position_name[:3].lower()
        col_code = position_name[3:].lower()
        
        row_group = self.row_groups.get(row_code, "unknown")
        t_cell_type = self.row_t_cell_types.get(row_code, "unknown")
        
        # NOTE: Complex logic for specific columns is hard to genericize perfectly in JSON 
        # without a complex schema. Preserving the original logic structure here for reference,
        # but defaulting to values from config if available.
        
        tumor_type = "unknown"
        # Example pseudo-logic derived from original script - user can modify this function
        try:
            col_index = int(col_code[1:])
             # Default fallback logic from original script
            if 2 <= col_index <= 5:
                tumor_type = "BLM_wt"
            elif 6 <= col_index <= 10:
                tumor_type = "BLM_gp100"
        except ValueError:
            pass

        condition = f"{row_group}|tumor={tumor_type}|tcell={t_cell_type}"
        return {
            "row_group": row_group,
            "t_cell_type": t_cell_type,
            "tumor_type": tumor_type,
            "condition": condition,
        }

    def process_position(
        self,
        position_dir: Path,
        overlap_fraction: Optional[float],
        overlap_pixels: Optional[int],
        target_height: Optional[int],
        output_dir: Path,
        hours_from_start: float = 0.0,
    ) -> Dict[str, Path]:
        file_map = self.collect_plane_files(position_dir)
        output_paths: Dict[str, Path] = {}
        
        # Determine channel mapping
        if hours_from_start == 0.0 and self.channel_labels_0h:
             channel_labels = self.channel_labels_0h
        else:
             channel_labels = self.channel_labels

        for channel, label in channel_labels.items():
            key_bottom = ("f01", channel)
            key_top = ("f02", channel)
            
            if key_bottom not in file_map or key_top not in file_map:
                continue
                
            planes_bottom = set(file_map[key_bottom].keys())
            planes_top = set(file_map[key_top].keys())
            common_planes = sorted(planes_bottom & planes_top)
            
            if not common_planes:
                continue
            
            max_proj: np.ndarray | None = None
            current_fraction = overlap_fraction
            
            for plane in common_planes:
                bottom = tifffile.imread(file_map[key_bottom][plane])
                top = tifffile.imread(file_map[key_top][plane])
                
                if overlap_pixels is not None:
                     current_fraction = overlap_pixels / top.shape[0] if top.shape[0] > 0 else 0
                
                stitched = self.stitch_vertical(
                    top=top,
                    bottom=bottom,
                    overlap_fraction=current_fraction if current_fraction is not None else 0.0,
                    overlap_pixels=overlap_pixels,
                    target_height=target_height
                )
                if max_proj is None:
                    max_proj = stitched
                else:
                    np.maximum(max_proj, stitched, out=max_proj)
            
            if max_proj is None:
                continue
                
            out_path = output_dir / f"{position_dir.name}_{label}_max.tiff"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            
            if out_path.exists():
                output_paths[channel] = out_path
                continue

            tifffile.imwrite(out_path, max_proj, compression="zlib")
            output_paths[channel] = out_path
            
        return output_paths

    def iter_position_dirs(self, images_dir: Path) -> Iterable[Path]:
        for candidate in sorted(images_dir.iterdir()):
            if candidate.is_dir() and POSITION_PATTERN.match(candidate.name):
                row = candidate.name[:3].lower()
                col = candidate.name[3:].lower()
                
                allowed_cols = self.position_selection.get(row)
                # If specific columns defined, filter. If empty/None, assume all for that row? 
                # Or if the row key is missing, skip row?
                # Logic: If row is in config, check cols. If cols is empty, allow all.
                if allowed_cols is not None:
                     if not allowed_cols or col in allowed_cols:
                         yield candidate

    def run(
        self,
        base_dir: Path,
        hs_dir: Path,
        output_root: Path,
        overlap_fraction: Optional[float],
        overlap_pixels: Optional[int],
        target_height: Optional[int],
        write_summary: bool,
        demo_mode: bool,
    ) -> None:
        meta_path = hs_dir / "_objmeta.txt"
        if not meta_path.exists():
            meta_path = hs_dir.parent / "_objmeta.txt"

        if meta_path.exists():
            measurements = self.parse_measurements(meta_path)
        else:
            measurements = self.discover_manual_measurements(hs_dir)
        
        selected_measurements = self.select_timepoints(measurements, demo_mode=demo_mode)
        
        if not selected_measurements:
            print("No measurements found matching criteria.")
            return
        
        output_root.mkdir(parents=True, exist_ok=True)
        summary_rows = []
        
        for index, measurement in enumerate(selected_measurements, start=1):
            hours_tag = f"{measurement.hours_from_start:.2f}h".replace(".", "p")
            meas_dir = hs_dir / measurement.guid
            if not meas_dir.exists():
                print(f"Skipping missing dir: {meas_dir}")
                continue
                
            images_dir = meas_dir / "images"
            if not images_dir.exists():
                images_dir = meas_dir
                
            meas_overlap = overlap_fraction
            
            if meas_overlap is None and overlap_pixels is None and target_height is None:
                inferred = self.infer_overlap_fraction(meas_dir)
                if inferred is not None:
                    meas_overlap = inferred
                    print(f"[{measurement.hours_from_start:.2f}h] Inferred overlap: {meas_overlap:.3%}")
                else:
                    meas_overlap = 0.30 # Default
            
            target_dir = output_root / f"{index:02d}_{hours_tag}_{measurement.guid[:8]}"
            print(f"Processing {measurement.guid} ({measurement.hours_from_start:.2f}h) -> {target_dir.name}")
            target_dir.mkdir(parents=True, exist_ok=True)
            
            position_rows = []
            for position_dir in self.iter_position_dirs(images_dir):
                outputs = self.process_position(
                    position_dir,
                    meas_overlap,
                    overlap_pixels,
                    target_height,
                    target_dir / position_dir.name,
                    hours_from_start=measurement.hours_from_start,
                )
                
                if outputs:
                    # Annotate position to get metadata
                    meta = self.annotate_position(position_dir.name)
                    
                    found_files = {k: str(v.relative_to(base_dir)) for k, v in outputs.items()}
                    
                    # Row data: position, row_group, condition, files_json
                    row_data = [
                        position_dir.name,
                        meta.get("row_group", "unknown"),
                        meta.get("condition", ""),
                        json.dumps(found_files)
                    ]
                    position_rows.append(row_data)
            
            if position_rows:
                # Write position_outputs.csv for this timepoint
                pos_out_path = target_dir / "position_outputs.csv"
                with pos_out_path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["position", "row_group", "condition", "files"])
                    writer.writerows(position_rows)
            
            file_count = sum(1 for _ in images_dir.glob("*")) if images_dir.exists() else 0
            summary_rows.append([
                index, measurement.name, measurement.iso_time, 
                measurement.hours_from_start, measurement.guid, 
                str(target_dir.relative_to(base_dir)), file_count
            ])
            
        if write_summary and summary_rows:
            summary_path = output_root / "run_summary.csv"
            with summary_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", "name", "time", "hours_from_start", "guid", "output_subdir", "file_count"])
                writer.writerows(summary_rows)
            print(f"Summary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Generic Opera Processing Skill")
    parser.add_argument("--config", type=Path, default="experiment_config.json", help="Path to JSON config")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--hs-subdir", type=Path, default=Path("rawdata"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--overlap", type=float)
    parser.add_argument("--overlap-pixels", type=int)
    parser.add_argument("--target-height", type=int)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--demo", action="store_true")
    
    args = parser.parse_args()
    
    processor = OperaProcessor(args.config)
    processor.run(
        base_dir=args.base_dir.resolve(),
        hs_dir=(args.base_dir / args.hs_subdir).resolve(),
        output_root=(args.base_dir / args.output_dir).resolve(),
        overlap_fraction=args.overlap,
        overlap_pixels=args.overlap_pixels,
        target_height=args.target_height,
        write_summary=args.summary,
        demo_mode=args.demo
    )

if __name__ == "__main__":
    main()
