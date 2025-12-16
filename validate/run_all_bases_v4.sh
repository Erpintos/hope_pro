# validate/run_all_bases_v4.sh
#!/usr/bin/env bash
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${BASE_DIR}/train/models/pintos_shock_v4_multibase.joblib"

# Ajusta las rutas a tus bases locales
VFDB_PATH="${BASE_DIR}/vfdb"
CUDB_PATH="${BASE_DIR}/cudb"
MITBIH_PATH="${BASE_DIR}/mitbih"
EDB_PATH="${BASE_DIR}/edb"
NSRDB_PATH="${BASE_DIR}/nsrdb"
FANTASIA_PATH="${BASE_DIR}/fantasia"

cd "${BASE_DIR}"

echo ">>> VALIDANDO VFDB..."
python3 validate/validate_base_v4.py --db VFDB --db_path "${VFDB_PATH}" --fs 250 --shock_model "${MODEL}"

echo ">>> VALIDANDO CUDB..."
python3 validate/validate_base_v4.py --db CUDB --db_path "${CUDB_PATH}" --fs 250 --shock_model "${MODEL}"

echo ">>> VALIDANDO MITBIH..."
python3 validate/validate_base_v4.py --db MITBIH --db_path "${MITBIH_PATH}" --fs 360 --shock_model "${MODEL}"

echo ">>> VALIDANDO EDB..."
python3 validate/validate_base_v4.py --db EDB --db_path "${EDB_PATH}" --fs 250 --shock_model "${MODEL}"

echo ">>> VALIDANDO NSRDB..."
python3 validate/validate_base_v4.py --db NSRDB --db_path "${NSRDB_PATH}" --fs 128 --shock_model "${MODEL}"

echo ">>> VALIDANDO FANTASIA..."
python3 validate/validate_base_v4.py --db FANTASIA --db_path "${FANTASIA_PATH}" --fs 250 --shock_model "${MODEL}"

echo ">>> RESUMEN ENGINE (final_decision)..."
python3 validate/summarize_bases_with_engine_v4.py