# Opera Image Processing & Analysis Skill

A reusable "skill" for processing and analyzing data from Opera Phenix high-content screening systems.

## Features
1.  **Image Processing**: Stitching, Max Projection.
2.  **Mask Generation**: Tumor (Otsu) and T-cells (DoG + Threshold).
3.  **Watershed**: Splitting clumped T-cells.
4.  **Analysis**:
    *   **Tumor Death**: SYTOX intensity inside tumor.
    *   **Residence**: Count/Fraction of T-cells inside tumor.
    *   **Migration**: Distance and directional metrics.

## Installation
1.  Copy `opera_processing_skill` folder to your project.
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Configure
Edit `experiment_config.json` to match your layout.
*   **channel_labels**: e.g., "01": "cell_death"
*   **row_groups**: Define which rows are "only_tumor", "co_culture", etc.
*   **fallback_rules**: If a group (e.g. "only_t_cell") needs masks from another row.
*   **comparisons**: Define specific comparisons for statistical bar plots (e.g., Mock vs gp100 at 48h).

### 2. Run Full Pipeline
To run extraction -> masking -> analysis in one go:
```bash
python run_full_pipeline.py --base-dir /path/to/project --hs-subdir rawdata
```

### 3. Run Individual Steps
*   **Images**: `python process_opera_generic.py ...`
*   **Masks**: `python generate_masks_generic.py ...`
*   **Watershed**: `python watershed_generic.py ...`
*   **Analysis**: `python analyze_tumor_death_generic.py ...`

## Output Structure
```
analysis_output_generic/
  run_summary.csv # Master index of timepoints
  timepoints_summary.csv # Duplicate index
  
  # Metrics
  tumor_death_metrics.csv
  tcell_residence_metrics.csv
  tcell_migration_metrics.csv
  
  # Masks
  watershed_masks/
  
  # Images
  01_00p00h_GUID.../
     r02c03/
       masks/
       ...images...
```
