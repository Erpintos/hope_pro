#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST FINAL DE SENSIBILIDAD MITDB 207 (4 Bloques x 10 min)
COMPLETADO: Corrige el error de frecuencia (HZ-RTM = 0.00)
"""

import wfdb
import numpy as np
from pathlib import Path
import sys

# Ajuste de path para importar dea_core desde tools/
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Usamos PintosBrain (V7) por compatibilidad con el modelo existente
from dea_core.engine_v7.brain import PintosBrain
from dea_core.engine_v8.rules_v8 import V8State, v8_step


REC = "207"
DB = "mitdb"

# Rutas donde buscar los archivos locales
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]


# ============================================================
# Cargar tramo del ECG (min_inicio – min_fin) - VERSIÓN LOCAL ROBUSTA
# ============================================================
def load_ecg(record, start_min, end_min):
    start_s = start_min * 60
    end_s = end_min * 60

    # 1. Intentar carga local (PRIORIDAD)
    for base in PHYSIONET_DIRS:
        cand1 = base / DB / record
        cand2 = base / DB / "1.0.0" / record 

        for p in [cand1, cand2]:
            if p.with_suffix(".hea").exists():
                try:
                    # Leemos header para saber fs
                    header = wfdb.rdheader(str(p))
                    fs = float(header.fs)
                    
                    i0 = int(start_s * fs)
                    i1 = int(end_s * fs)
                    
                    # Leemos solo el tramo necesario (más eficiente)
                    sig, _ = wfdb.rdsamp(str(p), channels=[0], sampfrom=i0, sampto=i1)
                    
                    print(f"   ✅ Cargado localmente: {p.name}")
                    return sig[:, 0].astype(np.float32), fs
                except Exception:
                    continue # Intentamos la siguiente ruta local

    # 2. Intentar descarga (SOLO SI FALLA LOCAL)
    print(f"   ⚠️ Archivos no encontrados localmente. Intentando descarga de PhysioNet...")
    try:
        header = wfdb.rdheader(record, pn_dir=DB)
        fs = float(header.fs)
        i0 = int(start_s * fs)
        i1 = int(end_s * fs)
        rec_data = wfdb.rdsamp(record, pn_dir=DB, sampfrom=i0, sampto=i1, channels=[0])
        return rec_data[0][:, 0].astype(np.float32), fs
        
    except Exception as e:
        raise FileNotFoundError(f"❌ FALLO TOTAL: No se pudo cargar {record}. Error red: {e}")


# ============================================================
# Ejecutar un bloque
# ============================================================
def run_block(name, start_min, end_min, brain):
    print(f"\n---------------------------------------------")
    print(f"  🔍 BLOQUE: {name}  ({start_min}-{end_min} min)")
    print("---------------------------------------------")

    try:
        ecg, fs_in = load_ecg(REC, start_min, end_min)
    except FileNotFoundError as e:
        print(f"❌ Error crítico: {e}")
        return

    win = 8     # 8 segundos
    step = 8    # sin solape para ver estadística general
    ws = int(win * fs_in)

    state = V8State()
    shock_windows = 0
    count = 0
    
    # Listas para acumular métricas para el resumen
    p_rf_list = []
    p_cnn_list = []
    p_ens_list = []
    score_list = []
    hz_list = []
    qrs_list = []

    # Bucle de análisis
    for i in range(0, len(ecg) - ws, ws):
        seg = ecg[i:i+ws]
        
        # 1. Inferencia (Brain V7)
        probs = brain.infer_window(seg, fs_in)
        
        # 2. Resamplear y pasar la FS correcta al motor de reglas
        win_250 = brain._resample_to_fs(seg, fs_in)
        
        # 3. Motor de Reglas V8
        dec, state, dbg = v8_step(
            ecg_250=win_250,      # <--- SEÑAL A 250 Hz (CORREGIDO)
            fs=brain.fs,          # <--- FS = 250.0 (CORREGIDO)
            probs=probs,
            state=state,
            qrs_ms=0.0            # Dummy QRS
        )

        if dec == "SHOCK_ADVISED":
            shock_windows += 1
            
        # Acumular métricas para el resumen
        p_rf_list.append(probs["p_rf"])
        p_cnn_list.append(probs["p_cnn"])
        p_ens_list.append(probs["p_ens"])
        score_list.append(dbg.get("score", 0.0))
        hz_list.append(dbg.get("df_rtm", 0.0)) # Ahora debe tener valores válidos
        qrs_list.append(dbg.get("qrs_ms", 0.0))


        count += 1

    # --- Stats globales del bloque ---
    def safe_stats(arr):
        if not arr: return 0.0, 0.0, 0.0
        a = np.asarray(arr, dtype=float)
        return float(np.min(a)), float(np.mean(a)), float(np.max(a))
        
    p_rf_min, p_rf_avg, p_rf_max = safe_stats(p_rf_list)
    p_cnn_min, p_cnn_avg, p_cnn_max = safe_stats(p_cnn_list)
    p_ens_min, p_ens_avg, p_ens_max = safe_stats(p_ens_list)
    sc_min, sc_avg, sc_max = safe_stats(score_list)
    hz_min, hz_avg, hz_max = safe_stats(hz_list)
    qrs_min, qrs_avg, qrs_max = safe_stats(qrs_list)


    print(f"Ventanas Analizadas: {count}")
    print(f"Ventanas SHOCK:      {shock_windows}\n")
    
    print(f"RF   p_shock  ->  min={p_rf_min:.3f}  avg={p_rf_avg:.3f}  max={p_rf_max:.3f}")
    print(f"CNN  p_shock  ->  min={p_cnn_min:.3f}  avg={p_cnn_avg:.3f}  max={p_cnn_max:.3f}")
    print(f"ENS  p_shock  ->  min={p_ens_min:.3f}  avg={p_ens_avg:.3f}  max={p_ens_max:.3f}")
    print(f"SCORE V8      ->  min={sc_min:.1f}  avg={sc_avg:.1f}  max={sc_max:.1f}")
    print(f"HZ-RTM / FREQ ->  min={hz_min:.2f}  avg={hz_avg:.2f}  max={hz_max:.2f}")
    print(f"QRS (dbg)     ->  min={qrs_min:.1f}  avg={qrs_avg:.1f}  max={qrs_max:.1f}")


    if shock_windows >= 5: # El umbral de persistencia es 5 ventanas
        print("➡️  VEREDICTO FINAL BLOQUE: ⚡ SHOCK")
    else:
        print("➡️  VEREDICTO FINAL BLOQUE: 🟢 NO_SHOCK")


# ============================================================
# MAIN
# ============================================================
def main():

    print("\n  TEST MITDB 207 (70% CNN – 30% RF) - Compatibilidad V7")
    print("  ======================================================\n")

    # --- DEFINIR RUTAS DE MODELOS V7 (Fallback seguro) ---
    rf_model_path = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
    cnn_model_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"
    
    print(f"Cargando RF: {rf_model_path.name}")
    print(f"Cargando CNN: {cnn_model_path.name}")

    # --- INICIALIZACIÓN V7 con PESOS NUEVOS ---
    try:
        brain = PintosBrain(
            rf_path=rf_model_path,
            cnn_path=cnn_model_path,
            fs=250.0,
            alpha_rf=0.30,   # 30% RF
            alpha_cnn=0.70,  # 70% CNN
        )
    except Exception as e:
        print(f"❌ Error cargando modelos: {e}")
        return

    # Ejecutar los 4 bloques de 10 minutos
    run_block("0–10 min (Inicio)", 0, 10, brain)
    run_block("10–20 min (Medio)", 10, 20, brain)
    run_block("20–30 min (Crisis?)", 20, 30, brain)
    run_block("30–40 min (Final)", 30, 40, brain)


if __name__ == "__main__":
    main()