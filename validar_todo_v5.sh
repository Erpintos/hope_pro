#!/usr/bin/env bash
set -e

MODEL="train/models/pintos_shock_v5_multibase.joblib"
REPORTS_DIR="validate/reports_v5"

mkdir -p "$REPORTS_DIR"

echo "=============================================="
echo " Ejecutando validación completa – PINTOS V5"
echo " Modelo: $MODEL"
echo "=============================================="

# --- VFDB ---
echo "=== VFDB ==="
python3 validate/validate_bases.py \
  --db VFDB \
  --db_path vfdb \
  --fs 250 \
  --shock_model "$MODEL"

# --- CUDB ---
echo "=== CUDB ==="
python3 validate/validate_bases.py \
  --db CUDB \
  --db_path cudb \
  --fs 250 \
  --shock_model "$MODEL"

# --- MITBIH ---
echo "=== MITBIH ==="
python3 validate/validate_bases.py \
  --db MITBIH \
  --db_path mitbih \
  --fs 360 \
  --shock_model "$MODEL"

# --- NSRDB ---
echo "=== NSRDB ==="
python3 validate/validate_bases.py \
  --db NSRDB \
  --db_path nsrdb \
  --fs 128 \
  --shock_model "$MODEL"

# --- FANTASIA ---
echo "=== FANTASIA ==="
python3 validate/validate_bases.py \
  --db FANTASIA \
  --db_path fantasia \
  --fs 250 \
  --shock_model "$MODEL"

echo "=============================================="
echo " Construyendo resúmenes V5 por umbral"
echo "=============================================="

# Escanear varios operating points a nivel paciente
for thr in 0.60 0.55 0.50 0.45 0.40 0.35; do
  echo "--- ratio_th = ${thr} ---"
  python3 validate/summarize_bases_with_engine_v5.py --ratio_th "${thr}"
done

echo
echo "✅ VALIDACIÓN COMPLETA V5 FINALIZADA"
echo "📂 Resultados en: ${REPORTS_DIR}"

