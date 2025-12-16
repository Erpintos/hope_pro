#!/bin/bash

RECORDS=(
  "mitbih/200"
  "mitbih/201"
  "mitbih/202"
  "mitbih/203"
  "mitbih/207"
  "mitbih/208"
  "mitbih/209"
  "mitbih/210"
  "mitbih/214"
)

QRS="pintos_mitbih_rf_from_7pro.joblib"
SHOCK="pintos_shock_rf.joblib"

echo "=========================================="
echo "     PINTOS DEA – MITBIH BATCH TEST       "
echo "=========================================="
echo ""

for rec in "${RECORDS[@]}"; do
    echo ">>> Ejecutando DEA sobre $rec ..."
    python3 simulate_dea.py \
        --rec "$rec" \
        --qrs_model "$QRS" \
        --shock_model "$SHOCK"

    echo "------------------------------------------"
done

echo "========== FIN DEL TEST COMPLETO =========="
