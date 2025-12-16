#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "==============================================="
echo "  ENTRENANDO SHOCK V6 DESDE BASES WFDB"
echo "==============================================="

python3 train/train_shock_v6_from_wfdb.py