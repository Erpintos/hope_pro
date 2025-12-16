#!/bin/bash

cd "$(dirname "$0")"

echo ">>> Ejecutando test MITDB 200 con Pintos_V7 (core híbrido)..."
echo

chmod +x test_mit200_v7.py
python3 test_mit200_v7.py

echo
echo ">>> Test MIT200 completado."
