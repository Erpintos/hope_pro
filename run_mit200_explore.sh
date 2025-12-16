#!/bin/bash

# Ejecutar exploración MITDB 200 usando Pintos_V7 Explore

cd "$(dirname "$0")"

echo ">>> Explorando MITDB 200 con Pintos_V7 (modo EXPLORE)..."
echo

# Asegurar permisos
chmod +x test_v7_mit200_explore.py

# Llamada principal
python3 test_v7_mit200_explore.py \
    --rec 200 \
    --db mitdb \
    --t_start 300 \
    --t_dur 240 \
    --win 8 \
    --step 2 \
    --out_dir debug_v7_explore

echo
echo ">>> Exploración completada."
