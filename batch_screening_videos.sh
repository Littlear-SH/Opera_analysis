#!/usr/bin/env bash
set -e
SKILL="/Volumes/990Pro/Users/Documents/PhD-thesis/P2_TPK/Data/TPK co-culture/opera_processing_skill"
BASE="/Volumes/990Pro/Users/Documents/PhD-thesis/P2_TPK/Data/TPK co-culture"
FIG="$BASE/Figure/screening"

run_video() {
    local patient=$1 exp=$2 well=$3 label=$4 skip=$5
    local adir="$BASE/$exp/analysis_output"
    local outdir="$FIG/$patient"
    mkdir -p "$outdir"

    local skip_arg=()
    [[ -n "$skip" ]] && skip_arg=(--skip-channels "$skip")

    python3 "$SKILL/make_timelapse.py" \
        --analysis-dir "$adir" \
        --well "$well" \
        --fps 4 \
        --dpi 150 \
        --cal-death-hours 9999 \
        --outdir "$outdir" \
        "${skip_arg[@]}" 2>&1

    mv -f "$outdir/${well}_timelapse.mp4" "$outdir/${patient}_${well}_${label}.mp4"
    echo "  ✓ ${patient}_${well}_${label}.mp4"
}

echo "=== TPK039 ==="
run_video TPK039 "260123 TPK039 co-culture SH" r02c02 tumor_only t_cells
run_video TPK039 "260123 TPK039 co-culture SH" r02c05 tumor_only t_cells
run_video TPK039 "260123 TPK039 co-culture SH" r02c10 tumor_only t_cells
run_video TPK039 "260123 TPK039 co-culture SH" r02c11 tumor_only t_cells
run_video TPK039 "260123 TPK039 co-culture SH" r04c07 co_culture ""

echo "=== TPK072 ==="
run_video TPK072 "260130 TPK072 co-culture SH" r02c02 tumor_only t_cells
run_video TPK072 "260130 TPK072 co-culture SH" r02c04 tumor_only t_cells
run_video TPK072 "260130 TPK072 co-culture SH" r02c06 tumor_only t_cells
run_video TPK072 "260130 TPK072 co-culture SH" r04c02 co_culture ""
run_video TPK072 "260130 TPK072 co-culture SH" r04c03 co_culture ""
run_video TPK072 "260130 TPK072 co-culture SH" r04c05 co_culture ""

echo "=== TPK077 ==="
run_video TPK077 "260116 TPK077 co-culture SH" r02c02 tumor_only t_cells
run_video TPK077 "260116 TPK077 co-culture SH" r02c03 tumor_only t_cells
run_video TPK077 "260116 TPK077 co-culture SH" r02c04 tumor_only t_cells
run_video TPK077 "260116 TPK077 co-culture SH" r04c02 co_culture ""
run_video TPK077 "260116 TPK077 co-culture SH" r04c03 co_culture ""
run_video TPK077 "260116 TPK077 co-culture SH" r04c04 co_culture ""
run_video TPK077 "260116 TPK077 co-culture SH" r04c05 co_culture ""

echo "=== ALL DONE ==="
