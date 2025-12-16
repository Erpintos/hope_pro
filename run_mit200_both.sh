#!/bin/bash

cd "$(dirname "$0")"

echo "==============================================="
echo ">>> Ejecutando MIT200 en modo DOBLE (V7) 🔥"
echo ">>> Determinista + Explore en paralelo"
echo "==============================================="
echo

# Permisos
chmod +x run_mit200_deterministic.sh
chmod +x run_mit200_explore.sh

# CPU turbo (reservamos 1 núcleo)
export OMP_NUM_THREADS=$(( $(sysctl -n hw.ncpu) - 1 ))
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS

echo ">>> Núcleos activos para Python: $OMP_NUM_THREADS"
echo

# Lanzamos ambos procesos en paralelo
./run_mit200_deterministic.sh 2>/dev/null &
PID1=$!

./run_mit200_explore.sh 2>/dev/null &
PID2=$!

echo ">>> Procesos lanzados:"
echo "    Determinista PID = $PID1"
echo "    Explore      PID = $PID2"
echo

# Esperar a que terminen
wait $PID1
echo ">>> Determinista finalizado."

wait $PID2
echo ">>> Explore finalizado."

echo
echo "==============================================="
echo ">>> TODOS LOS TESTS MIT200 FINALIZADOS ✔️"
echo "==============================================="
