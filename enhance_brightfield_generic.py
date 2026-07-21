#!/usr/bin/env python3

"""
Enhance Brightfield Images.
Applies Auto Contrast and Unsharp Masking to Brightfield Max Projections.
Parameters match user's Fiji workflow:
- Auto Contrast (Saturated 0.35% approx -> 0.3/99.7 percentile)
- Unsharp Mask: Radius=2.0, Amount=0.6
"""

import argparse
import csv
from pathlib import Path
import numpy as np
import tifffile
from skimage import exposure, filters, img_as_float, img_as_uint
from utils import load_config, parse_timepoints

def load_image(path):
    if not path.exists(): return None
    img = tifffile.imread(path)
    if img.ndim == 3: img = np.max(img, axis=0)
    return img

def enhance_image(img, radius=2.0, amount=0.6):
    # 1. Convert to float
    img_float = img_as_float(img)
    
    # 2. Apply Auto Contrast (Fiji-like)
    # Stretch roughly 0.35% (black) to 99.65% (white)
    p_low, p_high = np.percentile(img_float, (0.35, 99.65))
    img_rescaled = exposure.rescale_intensity(img_float, in_range=(p_low, p_high))
    
    # 3. Unsharp Mask
    # skimage unsharp_mask: out = image + (image - smooth) * amount
    # This matches 'Mask Weight' semantics in many tools
    img_sharpened = filters.unsharp_mask(img_rescaled, radius=radius, amount=amount)
    
    # Clip to valid range
    img_sharpened = np.clip(img_sharpened, 0, 1)
    
    # 4. Convert back to original dtype (assuming uint16 usually)
    if img.dtype == np.uint16:
        return img_as_uint(img_sharpened)
    else:
        # Default to uint16 for consistency if input was somehow else but float processing happened
        return img_as_uint(img_sharpened)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default="experiment_config.json")
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-dir", type=Path, default=Path("analysis_output_generic"))
    parser.add_argument("--hs-subdir", type=Path, default=Path("hs"), help="Subdir for raw data")
    parser.add_argument("--radius", type=float, default=2.0, help="Unsharp Mask Radius (Sigma)")
    parser.add_argument("--weight", type=float, default=0.6, help="Unsharp Mask Weight (Amount)")
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    # Resolve directories
    # Logic: To find run_summary.csv, we used analysis_dir.
    # To find raw images, we use base_dir / hs_subdir (if parse_timepoints returns absolute relative to base_dir??)
    # Actually, parse_timepoints uses base_dir to resolve output_subdir.
    # The raw data GUID dir is inside base_dir/hs_subdir usually?
    # Let's check run_summary 'guid' and assume structure: base_dir / hs_subdir / guid / ...
    
    result_dir = (args.base_dir / args.analysis_dir).resolve()
    summary_path = result_dir / "run_summary.csv"
    
    # We need to find the raw root.
    # If base_dir is "TPK experiment dir", hs_subdir is "hs".
    # If base_dir is "..", hs_subdir must include "TPK experiment dir/hs"?
    # The previous logic for analysis_dir was complex.
    # Let's rely on run_summary.csv for output location, but we need raw location.
    # Raw location is NOT in run_summary explicit path, but GUID is there.
    # We will assume raw_root = args.base_dir / args.hs_subdir
    
    raw_root = (args.base_dir / args.hs_subdir).resolve()
    
    timepoints = parse_timepoints(summary_path, args.base_dir)
    
    # Find Brightfield channel index (e.g. "03" from config)
    bf_channel_idx = None
    labels = config.get("channel_labels", {})
    for k, v in labels.items():
        if "brightfield" in v.lower():
            bf_channel_idx = k # Key is "03"
            bf_label = v
            break
            
    if not bf_channel_idx:
        print("Error: Could not identify 'brightfield' channel in config.")
        return

    print(f"Generating f01-only Enhanced Brightfield (Channel ID: {bf_channel_idx}, Label: {bf_label})...")
    print(f"Parameters: Radius={args.radius}, Weight={args.weight}")
    
    import re
    # FILE_PATTERN from process_opera_generic.py
    # r"^(r\d{2}c\d{2})(f\d{2})p(\d{2})-ch(\d{2})t(\d{2})\.tiff$"
    # Matches: r02c02f01p01-ch03t01.tiff
    FILE_PATTERN = re.compile(
        r"^(r\d{2}c\d{2})(f\d{2})p(\d{2})-ch(\d{2})t(\d{2})\.tiff$", re.IGNORECASE
    )

    count = 0
    
    for info in timepoints:
        tp_dir = info['output_subdir'] # Analysis output dir for this timepoint
        guid = info['guid']
        
        # Raw dir for this GUID
        # Try raw_root / guid
        raw_guid_dir = raw_root / guid
        if not raw_guid_dir.exists():
             # Try searching? Or assume guid folder name might vary?
             # process_opera uses hs_dir / child.name.
             # Let's assume strict match for now.
             print(f"Warning: Raw dir not found: {raw_guid_dir}")
             continue
             
        images_dir = raw_guid_dir / "images"
        if not images_dir.exists(): images_dir = raw_guid_dir
        
        # We generally iterate by output positions to know what to process
        if not tp_dir.exists(): continue
        
        for pos_path in tp_dir.iterdir():
            if not pos_path.is_dir(): continue
            pos_name = pos_path.name # e.g. r02c02
            
            # Find raw files for this position, field f01, channel BF
            # In images_dir / pos_name
            raw_pos_dir = images_dir / pos_name
            if not raw_pos_dir.exists():
                continue
                
            # Collect z-planes
            planes = []
            for f in raw_pos_dir.glob("*.tiff"):
                match = FILE_PATTERN.match(f.name)
                if match:
                    # r, f, p, ch, t
                    # match.groups() -> (rowcol, field, plane, ch, time)
                    m_rc, m_f, m_p, m_ch, m_t = match.groups()
                    if m_f == "f01" and m_ch == bf_channel_idx:
                        planes.append(f)
            
            if not planes:
                continue
                
            # Max Project
            stack = []
            for p_file in planes:
                img = tifffile.imread(p_file)
                stack.append(img)
            
            if not stack: continue
            
            # Stack into 3D array (planes, h, w)
            stack_arr = np.array(stack)
            max_proj = np.max(stack_arr, axis=0) # Max over planes
            
            # Save Raw Max Projection
            raw_out_name = f"{pos_name}_{bf_label}_f01_max.tiff"
            raw_out_path = pos_path / raw_out_name
            tifffile.imwrite(raw_out_path, max_proj, compression="zlib")
            
            # Enhance
            enhanced = enhance_image(max_proj, radius=args.radius, amount=args.weight)
            
            # Save
            out_name = f"{pos_name}_{bf_label}_f01_enhanced.tiff"
            out_path = pos_path / out_name
            tifffile.imwrite(out_path, enhanced, compression="zlib")
            count += 1
            
    print(f"Completed. Generated {count} f01-enhanced images.")

if __name__ == "__main__":
    main()
