#!/bin/bash

cd "$(dirname "$0")"

echo ">>> Generando reporte PDF V7 – MIT200 explore..."
echo

chmod +x test_v7_make_report.py

python3 test_v7_make_report.py \
  --csv debug_v7_explore/mitdb_200_300s_540s_v7.csv \
  --title "MITDB 200 – Explore 300–540s"

echo
echo ">>> Reporte explore listo."