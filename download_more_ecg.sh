#!/usr/bin/env bash

set -e

BASE_DIR="$HOME/ecg_bases"
mkdir -p "$BASE_DIR"
cd "$BASE_DIR"

echo "Descargando Icentia11k..."
wget -r -N -c -np https://physionet.org/files/icentia11k-continuous-ecg/1.0/

echo "Descargando PTB Diagnostic ECG (ptbdb)..."
wget -r -N -c -np https://physionet.org/files/ptbdb/1.0.0/

echo "Descargando PTB-XL..."
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/

echo "Descargando MIT-BIH AFDB..."
wget -r -N -c -np https://physionet.org/files/afdb/1.0.0/

echo "Descargando Long-Term AFDB..."
wget -r -N -c -np https://physionet.org/files/ltafdb/1.0.0/

echo "Descargando Sudden Cardiac Death Holter..."
wget -r -N -c -np https://physionet.org/files/sddb/1.0.0/

echo "⚠️ OJO: MIMIC-III Waveform es ENORME y requiere cuenta + acceso en PhysioNet."
echo "Cuando tengas acceso, podrás bajarla desde:"
echo "  https://physionet.org/content/mimic3wdb/1.0/"

echo "✅ Descarga de bases 7–12 completada en: $BASE_DIR"