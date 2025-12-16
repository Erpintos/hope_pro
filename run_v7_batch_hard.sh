#!/bin/bash

cd "$(dirname "$0")"

echo "==============================================="
echo ">>> V7 – BATERÍA DE EPISODIOS DUROS (MIT/AF/VF)"
echo "==============================================="
echo

# Turbo: todos los núcleos - 1 (como tú mandaste)
if command -v sysctl >/dev/null 2>&1; then
  NCPU=$(sysctl -n hw.ncpu)
  export OMP_NUM_THREADS=$((NCPU - 1))
  export MKL_NUM_THREADS=$OMP_NUM_THREADS
  export NUMEXPR_NUM_THREADS=$OMP_NUM_THREADS
  echo ">>> Núcleos activos para Python: $OMP_NUM_THREADS"
  echo
fi

chmod +x test_v7_mit200_deterministic.py
chmod +x test_v7_mit200_explore.py
chmod +x test_v7_make_report.py

# -------------------------
# Configuración de tramos
# -------------------------
# MITBIH: usamos mismo esquema que 200
MIT_RECS=("200" "203" "207" "208" "106" "118")
MIT_DB="mitdb"
MIT_TSTART_DET=120
MIT_TDUR_DET=240
MIT_TSTART_EXP=300
MIT_TDUR_EXP=240

# AFDB: un episodio largo, cogemos zona central
AF_RECS=("04015")
AF_DB="afdb"
AF_TSTART_DET=300
AF_TDUR_DET=240
AF_TSTART_EXP=600
AF_TDUR_EXP=240

# VFDB: episodios cortos de FV → tramo inicial + siguiente
VF_RECS=("418" "419" "420" "421" "423" "424" "425")
VF_DB="vfdb"
VF_TSTART_DET=0
VF_TDUR_DET=120
VF_TSTART_EXP=120
VF_TDUR_EXP=120

run_one() {
  local DB=$1
  local REC=$2
  local TSTART_DET=$3
  local TDUR_DET=$4
  local TSTART_EXP=$5
  local TDUR_EXP=$6

  echo "-----------------------------------------------"
  echo ">>> Procesando ${DB}/${REC}"
  echo "    Determinista: ${TSTART_DET}s → $((TSTART_DET+TDUR_DET))s"
  echo "    Explore     : ${TSTART_EXP}s → $((TSTART_EXP+TDUR_EXP))s"
  echo "-----------------------------------------------"

  # Determinista → CSV
  python3 test_v7_mit200_deterministic.py \
    --rec "${REC}" \
    --db "${DB}" \
    --t_start "${TSTART_DET}" \
    --t_dur "${TDUR_DET}" \
    --win 8 \
    --step 2 \
    --out_dir debug_v7_deterministic

  # Explore → CSV
  python3 test_v7_mit200_explore.py \
    --rec "${REC}" \
    --db "${DB}" \
    --t_start "${TSTART_EXP}" \
    --t_dur "${TDUR_EXP}" \
    --win 8 \
    --step 2 \
    --out_dir debug_v7_explore

  # Nombres esperados de los CSV
  local TEND_DET=$((TSTART_DET+TDUR_DET))
  local TEND_EXP=$((TSTART_EXP+TDUR_EXP))

  local CSV_DET="debug_v7_deterministic/${DB}_${REC}_${TSTART_DET}s_${TEND_DET}s_v7.csv"
  local CSV_EXP="debug_v7_explore/${DB}_${REC}_${TSTART_EXP}s_${TEND_EXP}s_v7.csv"

  # Report determinista (si existe)
  if [ -f "$CSV_DET" ]; then
    python3 test_v7_make_report.py \
      --csv "$CSV_DET" \
      --title "V7 – ${DB}/${REC} – Determinista ${TSTART_DET}-${TEND_DET}s"
  else
    echo "⚠️ No se encontró CSV determinista: $CSV_DET"
  fi

  # Report explore (si existe)
  if [ -f "$CSV_EXP" ]; then
    python3 test_v7_make_report.py \
      --csv "$CSV_EXP" \
      --title "V7 – ${DB}/${REC} – Explore ${TSTART_EXP}-${TEND_EXP}s"
  else
    echo "⚠️ No se encontró CSV explore: $CSV_EXP"
  fi

  echo
}

# -------------------------
# MITBIH
# -------------------------
echo ">>> MITBIH (bigeminismos, raros, etc.)"
for REC in "${MIT_RECS[@]}"; do
  run_one "$MIT_DB" "$REC" \
    "$MIT_TSTART_DET" "$MIT_TDUR_DET" \
    "$MIT_TSTART_EXP" "$MIT_TDUR_EXP"
done

# -------------------------
# AFDB
# -------------------------
echo ">>> AFDB (04015)"
for REC in "${AF_RECS[@]}"; do
  run_one "$AF_DB" "$REC" \
    "$AF_TSTART_DET" "$AF_TDUR_DET" \
    "$AF_TSTART_EXP" "$AF_TDUR_EXP"
done

# -------------------------
# VFDB
# -------------------------
echo ">>> VFDB (FV reales)"
for REC in "${VF_RECS[@]}"; do
  run_one "$VF_DB" "$REC" \
    "$VF_TSTART_DET" "$VF_TDUR_DET" \
    "$VF_TSTART_EXP" "$VF_TDUR_EXP"
done

echo
echo "==============================================="
echo ">>> BATERÍA COMPLETA V7 EJECUTADA"
echo "   CSV + PDF en debug_v7_deterministic / explore"
echo "==============================================="
