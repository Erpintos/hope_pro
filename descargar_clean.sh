#!/usr/bin/env bash

set -e

# 1. Definir y crear la carpeta limpia
BASE_DIR="$HOME/ecg_bases"
mkdir -p "$BASE_DIR"
cd "$BASE_DIR"

echo "========================================================"
echo " 🗑️  CARPETA LIMPIA: $BASE_DIR"
echo " 🚀 INICIANDO DESCARGA ORDENADA"
echo "========================================================"

# 2. Bloquear la descarga gigante
echo "❌ OMITIENDO 'Icentia11k' (2TB). Requiere AWS CLI."

# 3. Descargar las bases manejables (Barra de progreso activada)

echo "--------------------------------------------------------"
echo "⬇️  [1/5] Descargando PTB Diagnostic ECG (2.5 GB)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ptbdb/1.0.0/

echo "--------------------------------------------------------"
echo "⬇️  [2/5] Descargando PTB-XL (1.8 GB)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ptb-xl/1.0.3/

echo "--------------------------------------------------------"
echo "⬇️  [3/5] Descargando MIT-BIH AFDB (50 MB)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/afdb/1.0.0/

echo "--------------------------------------------------------"
echo "⬇️  [4/5] Descargando Long-Term AFDB (1.0 GB)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/ltafdb/1.0.0/

echo "--------------------------------------------------------"
echo "⬇️  [5/5] Descargando Sudden Cardiac Death (300 MB)..."
wget -r -N -c -np -q --show-progress https://physionet.org/files/sddb/1.0.0/

# 4. Finalización
echo ""
echo "========================================================"
echo "✅ ¡TODO LISTO!"
echo "📂 Tus datos están en: $BASE_DIR/physionet.org/files/"
echo "========================================================"
