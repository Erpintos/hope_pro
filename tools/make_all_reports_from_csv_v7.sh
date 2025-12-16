#!/bin/bash

# ===========================================================
# make_all_reports_from_csv_v7.sh
# Genera un PDF con ECG por cada CSV dentro de:
#   /debug_v7_fullscan/csv/
# y los guarda en:
#   /debug_v7_fullscan/pdf/
# ===========================================================

BASE="/Volumes/Crucial_X9/Proyecto/hope_pro"

# 📂 Carpeta donde están tus ~286 CSV
SRC_DIR="$BASE/debug_v7_fullscan/csv"

# 📁 Carpeta destino de los PDFs (se crea si no existe)
OUT_DIR="$BASE/debug_v7_fullscan/pdf"

# Python dentro del entorno venv
PY="$BASE/venv_tf/bin/python"

mkdir -p "$OUT_DIR"

echo "=============================================="
echo "  📂 Origen CSV : $SRC_DIR"
echo "  📁 Destino PDF: $OUT_DIR"
echo "=============================================="

cd "$BASE" || exit 1

shopt -s nullglob

count=0
for f in "$SRC_DIR"/*.csv; do
    base=$(basename "$f")
    rec="${base%.csv}"
    out_pdf="$OUT_DIR/${rec}.pdf"

    echo "➡️  Generando reporte para: $base"
    "$PY" test_v7_make_report.py --csv "$f" --out "$out_pdf"

    count=$((count + 1))
done

echo "=============================================="
echo "  ✅ Reportes generados: $count"
echo "  📁 Carpeta final: $OUT_DIR"
echo "=============================================="