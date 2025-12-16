#!/usr/bin/env bash

set -e

# Directorio base
BASE_DIR="$HOME/ecg_bases"
mkdir -p "$BASE_DIR"
cd "$BASE_DIR"

echo "========================================================"
echo " INICIANDO DESCARGA DE BASES DE DATOS ECG"
echo "========================================================"

# ---------------------------------------------------------
# 1. ICENTIA11K (SALTADA POR TAMAÑO)
# ---------------------------------------------------------
echo "❌ SALTANDO 'Icentia11k' (requiere AWS CLI para los 2TB)."

# ---------------------------------------------------------
# 2. BASES DE DATOS MANEJABLES
# ---------------------------------------------------------

echo "⬇️  [1/5] Descargando PTB Diagnostic ECG (ptbdb)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ptbdb/1.0.0/

echo "⬇️  [2/5] Descargando PTB-XL..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ptb-xl/1.0.3/

echo "⬇️  [3/5] Descargando MIT-BIH AFDB..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/afdb/1.0.0/

echo "⬇️  [4/5] Descargando Long-Term AFDB..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ltafdb/1.0.0/

echo "⬇️  [5/5] Descargando Sudden Cardiac Death Holter..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/sddb/1.0.0/

echo ""
echo "✅ ¡PROCESO COMPLETADO! Las bases pequeñas están listas."
echo "ℹ️  Para descargar Icentia11k (2TB), usa AWS CLI más tarde."
