#!/usr/bin/env python3

import numpy as np
import tifffile
from skimage import exposure, filters, img_as_float, img_as_ubyte
from pathlib import Path

# Target File
TARGET_PATH = Path("../260123 TPK039 co-culture SH/analysis_output/07_24p03h_f206f241/r02c05/r02c05_brightfield_f01_max.tiff")

def main():
    if not TARGET_PATH.exists():
        print(f"Error: File not found {TARGET_PATH}")
        return

    print(f"Processing {TARGET_PATH.name}...")
    
    # 1. Load Raw (16-bit)
    img = tifffile.imread(TARGET_PATH)
    img_float = img_as_float(img)
    
    # 2. Sharpen (Before RGB conversion, on high-bit depth data)
    # Radius = 5.0 (as requested previously)
    print("Applying Unsharp Mask (r=5.0, w=0.6)...")
    img_sharpened = filters.unsharp_mask(img_float, radius=5.0, amount=0.6)
    
    # 3. Auto-Contrast / Display Mapping (Simulating Fiji)
    # Fiji 'Auto' usually stretches min/max or percentile
    # We map this range to 0-1 for 8-bit conversion
    print("Applying Auto-Contrast (0.35% - 99.65%)...")
    p_low, p_high = np.percentile(img_sharpened, (0.35, 99.65))
    img_rescaled = exposure.rescale_intensity(img_sharpened, in_range=(p_low, p_high))
    
    # 4. Convert to 8-bit RGB ("RGB Color")
    print("Converting to 8-bit RGB...")
    img_8bit = img_as_ubyte(img_rescaled)
    
    # Create RGB (Duplicate channels)
    img_rgb = np.stack((img_8bit, img_8bit, img_8bit), axis=-1)
    
    # Save
    out_path = TARGET_PATH.parent / f"{TARGET_PATH.stem}_RGB_test.tiff"
    tifffile.imwrite(out_path, img_rgb, compression="zlib")
    
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()
