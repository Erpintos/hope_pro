#!/bin/bash

BASE_DIR="/Volumes/Crucial_X9/Proyecto/hope_pro"
OUT_DIR="$BASE_DIR/debug_v7_mix_test"
SCRIPT="$BASE_DIR/test_v7_mit200_explore.py"

mkdir -p "$OUT_DIR"

echo "🚀 Lanzando test combinado V7 (NO_SHOCK + SHOCK)..."
echo "📂 Guardando CSV en: $OUT_DIR"
echo ""

# --- LISTAS ---
NO_SHOCK_LIST=(
  "mitdb 100"
  "mitdb 101"
  "mitdb 106"
  "mitdb 118"
  "nsrdb 16265"
  "nsrdb 16272"
  "nsrdb 18184"
)

SHOCK_LIST=(
  "mitdb 200"
  "mitdb 203"
  "mitdb 207"
  "mitdb 208"
)

# --- NO SHOCK ---
echo "🔵 Testing NO_SHOCK episodes..."
for ep in "${NO_SHOCK_LIST[@]}"; do
    set -- $ep
    DB=$1
    REC=$2
    echo "→ $DB $REC"

    python "$SCRIPT" \
        --db "$DB" \
        --rec "$REC" \
        --t_start 0 \
        --t_dur 60 \
        --win 8 \
        --step 2 \
        --out_dir "$OUT_DIR"
done

# --- SHOCK ---
echo ""
echo "🔴 Testing SHOCK episodes..."
for ep in "${SHOCK_LIST[@]}"; do
    set -- $ep
    DB=$1
    REC=$2
    echo "→ $DB $REC"

    python "$SCRIPT" \
        --db "$DB" \
        --rec "$REC" \
        --t_start 0 \
        --t_dur 60 \
        --win 8 \
        --step 2 \
        --out_dir "$OUT_DIR"
done

echo ""
echo "🎉 MIX TEST COMPLETADO."
echo "📂 Resultados: $OUT_DIR"