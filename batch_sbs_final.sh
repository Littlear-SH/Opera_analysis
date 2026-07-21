#!/usr/bin/env bash
set -e
SKILL="/Volumes/990Pro/Users/Documents/PhD-thesis/P2_TPK/Data/TPK co-culture/opera_processing_skill"
BASE="/Volumes/990Pro/Users/Documents/PhD-thesis/P2_TPK/Data/TPK co-culture"
FIG="$BASE/Figure/screening"

run_sbs() {
    local patient=$1 exp=$2 coc_well=$3 to_well=$4
    local adir="$BASE/$exp/analysis_output"
    local outdir="$FIG/$patient"
    mkdir -p "$outdir"

    python3 "$SKILL/make_timelapse.py" \
        --analysis-dir   "$adir" \
        --well           "$coc_well" \
        --compare-well   "$to_well" \
        --compare-label  "Tumor only" \
        --main-label     "+ TILs" \
        --compare-skip-channels "t_cells" \
        --fps 4 \
        --dpi 150 \
        --cal-death-hours  9999 \
        --cal-tumor-well   "$to_well" \
        --cal-tumor-hours  48 \
        --death-scale 0.5 \
        --tcell-scale 2.0 \
        --outdir "$outdir" 2>&1

    mv -f "$outdir/${to_well}_vs_${coc_well}_sbs.mp4" \
          "$outdir/${patient}_${to_well}_vs_${coc_well}_sbs.mp4"
    mv -f "$outdir/${coc_well}_timelapse.mp4" \
          "$outdir/${patient}_${coc_well}_co_culture.mp4" 2>/dev/null || true
    echo "  ✓ ${patient}: ${to_well} vs ${coc_well}"
}

run_sbs TPK039 "260123 TPK039 co-culture SH" r04c07 r02c11
run_sbs TPK072 "260130 TPK072 co-culture SH" r04c02 r02c04
run_sbs TPK077 "260116 TPK077 co-culture SH" r04c04 r02c03

echo "=== ALL DONE ==="
