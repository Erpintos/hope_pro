#!/bin/bash
# Genera PDFs V7 para TODOS los CSV de debug_v7_fullscan/csv
# con ECG incluido.

set -e

PROJECT_ROOT="/Volumes/Crucial_X9/Proyecto/hope_pro"
CSV_DIR="$PROJECT_ROOT/debug_v7_fullscan/csv"
OUT_DIR="$PROJECT_ROOT/debug_v7_fullscan/pdf"

mkdir -p "$OUT_DIR"

echo "📂 Proyecto  : $PROJECT_ROOT"
echo "📂 CSVs      : $CSV_DIR"
echo "📂 PDFs OUT  : $OUT_DIR"
echo

cd "$PROJECT_ROOT"

for csv in "$CSV_DIR"/*_v7.csv; do
    [ -e "$csv" ] || continue

    base="$(basename "$csv")"
    name="${base%.csv}"
    out_pdf="$OUT_DIR/${name}_report.pdf"

    echo "🧾 Generando reporte para: $base"
    python features/test_v7_make_report.py "$csv" "$out_pdf" --title "$name"
done

echo
echo "✅ Reportes V7 generados en: $OUT_DIR"