#!/usr/bin/env python3

"""
Collect specific BF images for Figure generation.
Supports selecting specific wells or all wells.
"""

import argparse
from pathlib import Path
import shutil
import re

def main():
    parser = argparse.ArgumentParser(description="Collect images for figure generation")
    parser.add_argument("--source", type=Path, required=True, help="Source analysis output directory")
    parser.add_argument("--target", type=Path, required=True, help="Target figure directory")
    parser.add_argument("--wells", type=str, help="Comma-separated list of wells (e.g., r02c05,r05c02). If omitted, collects ALL wells.")
    parser.add_argument("--suffix", type=str, default="_brightfield_f01_max.tiff", help="File suffix to collect")
    
    args = parser.parse_args()
    
    if not args.source.exists():
        print(f"Error: Source not found {args.source}")
        return
        
    args.target.mkdir(parents=True, exist_ok=True)
    
    target_wells = set(args.wells.split(",")) if args.wells else None
    
    # Iterate timepoint folders
    # Sort them to maintain order
    subdirs = sorted([d for d in args.source.iterdir() if d.is_dir()])
    
    count = 0
    for subdir in subdirs:
        # Check if it looks like a timepoint folder (starts with digit)
        if not re.match(r"^\d{2}_", subdir.name):
            continue
            
        print(f"Processing Timepoint: {subdir.name}")
        
        # Create destination timepoint folder
        dest_tp_dir = args.target / subdir.name
        dest_tp_dir.mkdir(parents=True, exist_ok=True)
        
        # Iterate well folders in the timepoint dir
        for well_dir in subdir.iterdir():
            if not well_dir.is_dir(): continue
            well_name = well_dir.name
            
            # Filter wells if specified
            if target_wells and well_name not in target_wells:
                continue
                
            # Look for file
            filename = f"{well_name}{args.suffix}"
            src_file = well_dir / filename
            
            if src_file.exists():
                dest_file = dest_tp_dir / filename
                shutil.copy2(src_file, dest_file)
                # Verbose only if specific wells, else summary might be better
                if target_wells:
                    print(f"  Copied {filename}")
                count += 1
            else:
                if target_wells:
                    print(f"  Warning: File not found: {filename}")
                
    print(f"\nCompleted. Copied {count} images to {args.target}")

if __name__ == "__main__":
    main()
