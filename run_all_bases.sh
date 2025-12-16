#!/usr/bin/env bash

# Exportar PYTHONPATH automáticamente
export PYTHONPATH=$PWD:$PYTHONPATH

echo "=== Ejecutando validación completa DEA V4 ==="

python3 validate/validate_base_v4.py --db VFDB --db_path ./vfdb --fs 250
python3 validate/validate_base_v4.py --db CUDB --db_path ./cudb --fs 250
python3 validate/validate_base_v4.py --db MITBIH --db_path ./mitbih --fs 360
python3 validate/validate_base_v4.py --db EDB --db_path ./edb --fs 250
python3 validate/validate_base_v4.py --db NSRDB --db_path ./nsrdb --fs 128
python3 validate/validate_base_v4.py --db FANTASIA --db_path ./fantasia --fs 250

echo "=== Validación completada ==="