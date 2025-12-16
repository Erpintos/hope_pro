#!/usr/bin/env bash
set -e

echo "========================================="
echo "🏥 FASE 1: SEGURIDAD (NO SHOCK ESPERADO)"
echo "========================================="

echo "▶️ Validando MITBIH (Arritmias - fs=360)..."
python3 validate/validate_base_v5.py --db MITBIH --db_path ./mitbih --fs 360

echo "▶️ Validando NSRDB (Sanos - fs=128)..."
python3 validate/validate_base_v5.py --db NSRDB --db_path ./nsrdb --fs 128

echo "▶️ Validando FANTASIA (Sanos - fs=250)..."
python3 validate/validate_base_v5.py --db FANTASIA --db_path ./fantasia --fs 250

echo "▶️ Validando EDB (Isquemia - fs=250)..."
python3 validate/validate_base_v5.py --db EDB --db_path ./edb --fs 250

echo "========================================="
echo "⚡ FASE 2: EFICACIA (SHOCK ESPERADO)"
echo "========================================="

echo "▶️ Validando VFDB (Fibrilación Maligna - fs=250)..."
python3 validate/validate_base_v5.py --db VFDB --db_path ./vfdb --fs 250

echo "▶️ Validando CUDB (Taquicardia Ventricular - fs=250)..."
python3 validate/validate_base_v5.py --db CUDB --db_path ./cudb --fs 250

echo "✅ TODO TERMINADO"