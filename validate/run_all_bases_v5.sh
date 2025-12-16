#!/usr/bin/env bash
set -e

# Ejecutar desde la raíz del proyecto hope_pro
# Asegúrate de haber exportado:
#   export PYTHONPATH=$PWD:$PYTHONPATH
#   source venv/bin/activate

MODEL="train/models/pintos_shock_v5_multibase.joblib"

echo "Usando modelo: $MODEL"
echo "===================================="
echo " Validando bases con ENGINE V5 ..."
echo "===================================="

python3 validate/validate_base_v4.py --db VFDB --db_path ./vfdb --fs 250 --shock_model "$MODEL"
python3 validate/validate_base_v4.py --db CUDB --db_path ./cudb --fs 250 --shock_model "$MODEL"
python3 validate/validate_base_v4.py --db MITBIH --db_path ./mitdb --fs 250 --shock_model "$MODEL"
python3 validate/validate_base_v4.py --db EDB --db_path ./edb --fs 250 --shock_model "$MODEL"
python3 validate/validate_base_v4.py --db NSRDB --db_path ./nsrdb --fs 250 --shock_model "$MODEL"
python3 validate/validate_base_v4.py --db FANTASIA --db_path ./fantasia --fs 250 --shock_model "$MODEL"

echo
echo "===================================="
echo "  Resumen por ratio (summarize_bases_v4.py)"
echo "===================================="

python3 validate/summarize_bases_v4.py --ratio_th 0.35
python3 validate/summarize_bases_v4.py --ratio_th 0.30

echo
echo "===================================="
echo "  Resumen por ENGINE V5"
echo "===================================="

python3 validate/summarize_bases_with_engine_v5.py