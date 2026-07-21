import pandas as pd
import argparse
from pathlib import Path

def export_summary(input_csv, output_csv):
    if not Path(input_csv).exists():
        print(f"File not found: {input_csv}")
        return

    df = pd.read_csv(input_csv)
    
    # Create formatted ID
    df['Well_Timepoint'] = df.apply(
        lambda r: f"{r['position']}_{int(round(r['hours']))}h", 
        axis=1
    )
    
    # Select and Rename columns
    output_df = df[[
        'Well_Timepoint', 
        'position', 
        'hours', 
        'tumor_area_px', 
        'death_intensity_sum', 
        'death_intensity_mean'
    ]].copy()
    
    output_df.columns = [
        'Well_Timepoint', 
        'Position', 
        'Time_Hours', 
        'Tumor_Mask_Area_px', 
        'Sytox_Total_Intensity_Inside', 
        'Sytox_Mean_Intensity_Inside'
    ]
    
    # Sort for consistent checking
    output_df = output_df.sort_values(by=['Position', 'Time_Hours'])
    
    output_df.to_csv(output_csv, index=False)
    print(f"Exported summary table to: {output_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    
    export_summary(args.input_csv, args.output_csv)
