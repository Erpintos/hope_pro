#!/bin/bash

cd "$(dirname "$0")"

echo ">>> V7 – MITDB 200 (minutos 7 a 9: 420s → 540s)"
echo

# Turbo CPU: todos los núcleos - 1
if command -v sysctl >/dev/null 2>&1; then
  NCPU=$(sysctl -n hw.ncpu)
  export OMP_NUM_THREADS=$((NCPU - 1))
  export MKL_NUM_THREADS=$OMP_NUM_THREADS
  export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
  echo ">>> Núcleos activos para Python: $OMP_NUM_THREADS"
  echo
fi

chmod +x test_v7_mit200_explore.py
chmod +x test_v7_make_report.py

OUT_DIR="debug_v7_mit200_7to9"
mkdir -p "$OUT_DIR"

# 1) Generar CSV 420–540 s
python3 test_v7_mit200_explore.py \
    --rec 200 \
    --db mitdb \
    --t_start 420 \
    --t_dur 120 \
    --win 8 \
    --step 2 \
    --out_dir "$OUT_DIR"

CSV_PATH="${OUT_DIR}/mitdb_200_420s_540s_v7.csv"

# 2) Generar PDF con ECG + RF + CNN + ratio + debt + decisión
if [ -f "$CSV_PATH" ]; then
    python3 test_v7_make_report.py \
        --csv "$CSV_PATH" \
        --title "V7 – MITDB 200 – 7–9 min (420–540s)"
    echo
    echo ">>> Reporte listo: ${CSV_PATH%.csv}_report.pdf"
else
    echo "⚠️ No se encontró CSV: $CSV_PATH"
fi