#!/usr/bin/env bash
set -e

echo "=== TODOS LOS PARTIDOS – ENGINE V5 (Weighted Voting) ==="

DBS=(vfdb cudb mitbih fantasia nsrdb)
MODELO="train/models/pintos_shock_v5_multibase.joblib"
SIM="simulate_engine_v5.py"

# Carpeta para guardar los logs
mkdir -p report_v5

for DB in "${DBS[@]}"; do
    echo
    echo ">>> BASE: $DB"

    if [ ! -d "$DB" ]; then
        echo "    (Saltando $DB: carpeta no encontrada)"
        continue
    fi

    # 1º intentamos con .dat
    REC_LIST=$(ls "$DB"/*.dat 2>/dev/null | sed 's/\.dat$//' | xargs -n1 basename)

    # Si no hay .dat, usamos .hea
    if [ -z "$REC_LIST" ]; then
        REC_LIST=$(ls "$DB"/*.hea 2>/dev/null | sed 's/\.hea$//' | xargs -n1 basename)
    fi

    for REC in $REC_LIST; do
        echo "---> Jugando $DB / $REC"

        python3 "$SIM" \
            --db "$DB" \
            --record "$REC" \
            --db_path "$DB" \
            --model "$MODELO" \
            --out "report_v5/${DB}_${REC}.log" || true
    done
done

echo
echo "=== FIN – TODOS LOS PARTIDOS EJECUTADOS ==="