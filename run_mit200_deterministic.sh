#!/bin/bash

cd "$(dirname "$0")"

echo ">>> Ejecutando test determinista MITDB 200 (V7)..."
echo

chmod +x test_v7_mit200_deterministic.py

python3 test_v7_mit200_deterministic.py \
    --rec 200 \
    --db mitdb \
    --t_start 120 \
    --t_dur 240 \
    --win 8 \
    --step 2 \
    --out_dir debug_v7_deterministic

echo
echo ">>> Test determinista completado."
