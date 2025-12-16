#!/usr/bin/env bash
set -e

MODEL="train/models/pintos_shock_v5_multibase.joblib"
WIN=2.0      # ventana en segundos (simulate_dea)
STEP=0.5     # paso en segundos

LOG_DIR="validate/reports_v5"
mkdir -p "$LOG_DIR"

echo "===================================="
echo "  PINTOS ENGINE V5 - PARTIDOS DUROS"
echo "  Modelo: $MODEL"
echo "  win_sec=${WIN}, step_sec=${STEP}"
echo "===================================="


###############################
# 1) VFDB - casos difíciles
###############################
echo
echo "=== VFDB – partidos duros (casos con ratio baja en RF) ==="

# Lista basada en tu JSON: registros con shock_ratio bajo o en zona gris
VFDB_HARD="419 420 424 425 426 427 428 429 430"

for rec in $VFDB_HARD; do
  echo
  echo "------ VFDB $rec ------"
  python3 simulate_dea.py \
    --ecg "vfdb/${rec}" \
    --shock_model "$MODEL" \
    --win_sec "$WIN" \
    --step_sec "$STEP" \
    | tee "${LOG_DIR}/engine_v5_vfdb_${rec}.log"
done


###############################
# 2) MITBIH - partidos duros
###############################
echo
echo "=== MITBIH – partidos duros (registros clásicos difíciles) ==="

MITBIH_HARD="200 203 207 208 210 214"

for rec in $MITBIH_HARD; do
  echo
  echo "------ MITBIH $rec ------"
  python3 simulate_dea.py \
    --ecg "mitbih/${rec}" \
    --shock_model "$MODEL" \
    --win_sec "$WIN" \
    --step_sec "$STEP" \
    | tee "${LOG_DIR}/engine_v5_mitbih_${rec}.log"
done


###############################
# 3) NSRDB – NO_SHOCK estable
###############################
echo
echo "=== NSRDB – ritmos NO_SHOCK (sanotes) ==="

# Pon aquí algún registro que tengas descargado (ajusta la lista a lo que tengas en nsrdb/)
NSRDB_LIST="16265"

for rec in $NSRDB_LIST; do
  echo
  echo "------ NSRDB $rec ------"
  python3 simulate_dea.py \
    --ecg "nsrdb/${rec}" \
    --shock_model "$MODEL" \
    --win_sec "$WIN" \
    --step_sec "$STEP" \
    | tee "${LOG_DIR}/engine_v5_nsrdb_${rec}.log"
done


echo
echo "===================================="
echo "   PARTIDOS DUROS ENGINE V5 LISTOS"
echo "   Logs en: ${LOG_DIR}"
echo "===================================="
