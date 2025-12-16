#!/bin/bash

# Entrar en la carpeta del proyecto
cd "/Volumes/Crucial_X9/Proyecto/hope_pro" || exit 1

echo ">>> Ejecutando MINI TEST de features V7..."
python features/test_features_v7_mini.py --csv train/shock_windows_new_global.csv
echo ">>> MINI TEST completado."
