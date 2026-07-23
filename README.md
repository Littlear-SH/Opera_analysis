# Opera Image Processing & Analysis Skill

A reusable "skill" for processing and analyzing data from Opera Phenix high-content screening systems.

## Repository layout

```
engine/      Dataset-agnostic processing & analysis (config-driven).
             process_opera / generate_masks / watershed / analyze_*_generic / utils
pipelines/   Per-experiment runners that chain the engine steps (run_*_pipeline.py)
configs/     Per-experiment channel/well configs (config_*.json)
plots/
  plot_config.py / plot_config.json   Shared experiment definitions for plots
  shared/     Config-driven, reusable plots (take --plot-config)
  cellline/   Cell-line comparison plots (also config-driven)
  tpk/        TPK-cohort-specific plots (EXPERIMENTS still inline)
  nfat/       NFAT reporter plots
  generic/    Generic per-experiment plots (depend on engine/utils)
  schematics/ Method schematic figures
metadata/    Per-experiment well→condition maps (well_metadata_*.py)
qc/          QC / verification plot generators, incl. plate montages
video/       Timelapse & side-by-side movie scripts
debug/       Ad-hoc debug / one-off helpers
```

Run any script directly, e.g.:

```bash
python plots/shared/plot_tumor_killing_tils.py --plot-config plots/plot_config.json
python pipelines/run_etratio_pipeline.py

# Experiment-specific scripts take --exp-dir (default: their own experiment)
python plots/nfat/plot_etratio_results.py --exp-dir "/path/to/experiment"
python qc/plot_well_montage.py --timepoint last --channels tumor t_cells
```

Scripts under `plots/shared`, `plots/cellline`, and `plots/generic` add the
needed sibling dir to `sys.path` at import time, so they work regardless of the
current working directory.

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

## Plotting on a New Dataset

Analysis scripts (`*_generic.py`) take `--config` / `--base-dir`.
Plotting scripts (`plot_*.py`) read their experiment definitions from
**`plot_config.json`** instead of hard-coded paths.

### Config layout
```jsonc
{
  "roots":   { "tpk": "..", "cell_line": "../../cell line" },  // relative to the config file
  "cohorts": {
    "tpk": [
      { "id": "Patient #1", "root": "tpk",
        "dir": "260123 TPK039 co-culture SH",
        "analysis_subdir": "analysis_output",
        "color": "#457B9D", "marker": "s",
        "exclude": ["r06c07"],                 // wells dropped from every plot
        "heatmap_well": "r04c07",              // single-well spatiotemporal heatmap
        "groups": { "til": "tumor_plus_tils_10_1", "tumor_only": "only_tumor" } }
    ]
  },
  "output_dirs": { "tpk": "../Figure" },
  "timepoints":  { "tpk": { "valid_hours": [0, 4, "…", 96], "max_hours": 97.0, "ref_hour": 4.0 } }
}
```

### Reuse on a new experiment
1. Copy `plots/plot_config.json` → `my_experiment.json`
2. Edit `roots`, the cohort entries (dir / colours / excluded wells / row-group names)
   and the `timepoints` grid
3. Validate that every path resolves:
   ```bash
   python plots/plot_config.py --plot-config my_experiment.json
   ```
4. Run any plot script against it:
   ```bash
   python plots/shared/plot_tumor_killing_tils.py --plot-config my_experiment.json
   ```

### Config-driven scripts
`plot_tumor_killing_tils.py`, `plot_chemotaxis_index.py`, `plot_density_ratio.py`,
`plot_infiltration_tpk.py`, `plot_excess_killing_tpk.py`,
`plot_cellline_comparison.py`, `plot_cellline_spatiotemporal_heatmap.py`

Other `plot_*.py` scripts still define `EXPERIMENTS` inline and need manual edits.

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
