#!/usr/bin/env bash
set -e

# Ir al directorio del script (raíz del proyecto)
cd "$(dirname "$0")"

echo ">>> Activando entorno virtual..."
source venv/bin/activate

SCRIPT="validate/summarize_bases_with_engine_v4.py"

if [ ! -f "$SCRIPT" ]; then
  echo "ERROR: No se encuentra $SCRIPT"
  exit 1
fi

# Lista de umbrales a evaluar
THRESHOLDS=(
  0.60
  0.55
  0.50
  0.45
  0.40
  0.35
  0.30
  0.25
)

for th in "${THRESHOLDS[@]}"; do
  echo
  echo "=============================================="
  echo "   Ejecutando OP con ratio_th = $th"
  echo "=============================================="
  echo

  python3 "$SCRIPT" --ratio_th "$th"

  echo
  echo "------ FIN OP ratio_th = $th ------"
  echo
done

echo "✅ Todas las simulaciones de operating point han terminado."