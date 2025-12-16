#!/bin/bash

cd /Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro
source venv/bin/activate

LOGFILE="metricas_$(date +%Y%m%d_%H%M).txt"

(
echo "========= MIT-BIH ========="
python3 validate_mitbih_pro.py
python3 validate_mitbih_lite.py

echo "========= QTDB ========="
python3 validate_qtdb_pro.py
python3 validate_qtdb_lite.py

echo "========= EDB ========="
python3 validate_edb_pro.py
python3 validate_edb_lite.py

echo "========= NSTDB ========="
python3 validate_nstdb_pro.py
python3 validate_nstdb_lite.py

echo "========= FANTASIA ========="
python3 validate_fantasia_pro.py
python3 validate_fantasia_lite.py

) | tee "$LOGFILE"

echo ""
echo ">>> MÉTRICAS COMPLETADAS"
echo ">>> Archivo generado: $LOGFILE"