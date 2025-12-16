#!/usr/bin/env bash
set -e

echo "=== PARTIDOS DUROS – ENGINE V5 (Weighted Voting) ==="

# Carpeta donde están las bases
BASES="./"   # O usa la ruta absoluta: /Users/.../hope_pro

# --- MITBIH ---
echo
echo ">>> [mitbih] 106"
python3 simulate_engine_v5.py \
    --db MITBIH \
    --record 106 \
    --db_path "$BASES/mitbih"

echo
echo ">>> [mitbih] 118"
python3 simulate_engine_v5.py \
    --db MITBIH \
    --record 118 \
    --db_path "$BASES/mitbih"

# --- SIGUE IGUAL PARA TODAS ---
