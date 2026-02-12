#!/bin/bash

# 1. Verificar si se pasó un argumento
if [ -z "$1" ]; then
    echo "❌ Error: Debes pasar el nombre del archivo CSV."
    echo "Uso: ./audit_hope.sh nombre_del_archivo.csv"
    exit 1
fi

FILE=$1

# 2. Verificar si el archivo existe realmente en este directorio
if [ ! -f "$FILE" ]; then
    echo "❌ Error: El archivo '$FILE' no existe en este directorio."
    echo "Directorio actual: $(pwd)"
    echo "Archivos CSV disponibles aquí:"
    ls *.csv 2>/dev/null || echo "  (Ninguno)"
    exit 1
fi

echo "--------------------------------------------------"
echo "🚀 AUDITANDO MOTOR HOPE: $FILE"
echo "--------------------------------------------------"

python3 << optEOF
import pandas as pd
import numpy as np
import sys

try:
    df = pd.read_csv('$FILE')
    
    # Mapeo de las 19 evidencias + 3 core
    metrics = {
        'p_ens': (0, 1), 'phys': (0, 1), 'sqi': (0, 1), 
        'ene01': (0, 1), 'org01': (0, 1), 'spec_coh': (-1, 1),
        'lpm': (20, 300), 'df_hz': (0.5, 15), 'qrs_width_ms': (20, 500),
        'spectral_flatness': (0, 1), 'amp_ptp_mv': (0, 10)
    }

    print(f"📊 Filas: {len(df)} | Columnas detectadas: {len(df.columns)}")
    print("-" * 50)
    print(f"{'MÉTRICA':<18} | {'ESTADO':<8} | {'MIN':<8} | {'MAX':<8}")
    print("-" * 50)

    for m, r in metrics.items():
        if m in df.columns:
            mi, ma = df[m].min(), df[m].max()
            status = "✅ OK" if (mi >= r[0] and ma <= r[1]) else "❌ ESCALA"
            print(f"{m:<18} | {status:<8} | {mi:<8.2f} | {ma:<8.2f}")
        else:
            print(f"{m:<18} | ⚠️ N/D")

    # Búsqueda de Incongruencias Físicas (Tu regla de oro)
    print("-" * 50)
    # Regla: Si la señal es perfecta pero el ritmo no cuadra con la frecuencia espectral
    inc = df[(df['sqi'] > 0.90) & (df['lpm'] < 100) & (df['df_hz'] > 4.0)]
    
    if len(inc) > 0:
        print(f"🚨 PELIGRO: {len(inc)} ventanas con INCONGRUENCIA detectadas.")
        print("Estas ventanas podrían causar Falsos SHOCK:")
        cols = ['start_s', 'lpm', 'df_hz', 'final_decision']
        print(inc[cols].head(10).to_string(index=False))
    else:
        print("✅ No se detectan incoherencias (LPM vs HZ) en señal limpia.")

except Exception as e:
    print(f"❌ Error crítico procesando CSV: {e}")

optEOF
