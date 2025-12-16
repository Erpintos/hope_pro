#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_24_episodes_turbo.py
-------------------------
Script de validación masiva para PintosV8.
Recorre 24 episodios (Shock, No Shock, Borderline) y genera métricas.
"""

from __future__ import annotations

import sys
import csv
import time
import numpy as np
import wfdb
import scipy.signal
from pathlib import Path

# ==================================================
# 1. CONFIGURACIÓN DE RUTAS
# ==================================================
# Asumimos que este script está en hope_pro/tools/
# ROOT debe ser hope_pro/
ROOT = Path(__file__).resolve().parents[1]

# Añadir ROOT al path para importar dea_core
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Dónde guardar los CSVs de resultados
OUT_DIR = ROOT / "debug_v8"

# Dónde buscar las bases de datos (WFDB)
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

# ==================================================
# 2. IMPORTAR EL MOTOR
# ==================================================
try:
    from dea_core.engine_v7.brain import PintosBrain
    from dea_core.engine_v8.rules_v8 import V8State, v8_step
except ImportError as e:
    print(f"❌ Error importando el motor: {e}")
    print(f"   Asegúrate de ejecutar esto desde hope_pro/ o hope_pro/tools/")
    sys.exit(1)

# ==================================================
# 3. BATERÍA DE TEST (24 EPISODIOS)
# ==================================================
TEST_BATTERY = [
    # --- GRUPO A: SHOCK CLARÍSIMO (VFDB/MITDB) ---
    ("vfdb", "418", "SHOCK"),
    ("vfdb", "419", "SHOCK"),
    ("vfdb", "420", "SHOCK"),
    ("vfdb", "421", "SHOCK"),
    ("vfdb", "422", "SHOCK"),
    ("vfdb", "424", "SHOCK"),
    ("vfdb", "426", "SHOCK"),
    ("mitdb", "207", "SHOCK"), # FV Real

    # --- GRUPO B: NO SHOCK CLARÍSIMO (NSR) ---
    ("mitdb", "100", "NO_SHOCK"),
    ("mitdb", "101", "NO_SHOCK"),
    ("mitdb", "103", "NO_SHOCK"),
    ("mitdb", "113", "NO_SHOCK"),
    ("mitdb", "115", "NO_SHOCK"),
    ("mitdb", "117", "NO_SHOCK"),
    ("mitdb", "123", "NO_SHOCK"),
    ("mitdb", "118", "NO_SHOCK"),

    # --- GRUPO C: BORDERLINE / DUROS ---
    ("mitdb", "200", "NO_SHOCK"), # Bigeminismo
    ("mitdb", "203", "NO_SHOCK"), # Hard Negative
    ("mitdb", "208", "NO_SHOCK"), # TVNS / Couplets
    ("mitdb", "106", "NO_SHOCK"), # PVCs anchos
    ("mitdb", "119", "NO_SHOCK"), 
    ("mitdb", "221", "NO_SHOCK"), 
    ("mitdb", "233", "NO_SHOCK"), 
    ("mitdb", "202", "NO_SHOCK"), 
]

# ==================================================
# 4. UTILIDADES (Carga y QRS)
# ==================================================
def _find_record_path(db: str, record: str) -> Path | None:
    for base in PHYSIONET_DIRS:
        candidates = [base / db / record, base / db / "1.0.0" / record]
        for sub in candidates:
            if sub.with_suffix(".hea").exists():
                return sub
    return None

def load_record(db: str, record: str):
    path = _find_record_path(db, record)
    if path is None:
        raise FileNotFoundError(f"No encuentro {db}/{record}")
    sig, meta = wfdb.rdsamp(str(path), channels=[0])
    return sig[:, 0].astype(np.float32), float(meta["fs"])

def generate_windows(ecg, fs, win_len=8.0, step=2.0):
    # Limitamos a 5 mins (300s) para test rápido. Quitar límite para full.
    LIMIT_SAMPLES = int(300 * fs) 
    ecg = ecg[:LIMIT_SAMPLES].flatten()
    
    times, windows = [], []
    t = win_len / 2.0
    while t + win_len / 2.0 <= (len(ecg) / fs):
        i1 = int((t - win_len / 2.0) * fs)
        i2 = int((t + win_len / 2.0) * fs)
        if i2 > i1 and i2 <= len(ecg):
            times.append(t)
            windows.append(ecg[i1:i2])
        t += step
    return np.array(times, dtype=np.float32), windows

def _simple_qrs_width_estimate(sig: np.ndarray, fs: float) -> float:
    """Estimador rápido de QRS Width usando SciPy (sin Neurokit)."""
    try:
        # Filtro paso banda 5-20Hz para resaltar QRS
        sos = scipy.signal.butter(2, [5, 20], 'bandpass', fs=fs, output='sos')
        filt = scipy.signal.sosfilt(sos, sig)
        
        # Encontrar pico máximo en el centro (evitar bordes)
        margin = int(0.1 * fs)
        if len(filt) < 2 * margin: return 0.0
        
        region = np.abs(filt[margin:-margin])
        if len(region) == 0: return 0.0
        
        peak_idx = np.argmax(region) + margin
        peak_val = np.abs(filt[peak_idx])
        
        if peak_val < 1e-3: return 0.0 # Silencio/Asistolia
        
        # Medir ancho a media altura (0.5 * max)
        half_height = 0.5 * peak_val
        left, right = peak_idx, peak_idx
        
        while left > 0 and np.abs(filt[left]) > half_height: left -= 1
        while right < len(filt)-1 and np.abs(filt[right]) > half_height: right += 1
        
        width_ms = ((right - left) / fs) * 1000.0
        
        # Corrección heurística (base vs media altura)
        return width_ms * 1.8 
    except:
        return 0.0

# ==================================================
# 5. MAIN
# ==================================================
def main():
    print("🏎️  INICIANDO TEST DE ESTRÉS V8 (24 EPISODIOS)...")
    
    # Crear carpeta de salida
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📂 Resultados en: {OUT_DIR}")

    # Cargar modelos
    rf_path = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
    cnn_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"
    
    try:
        brain = PintosBrain(rf_path=rf_path, cnn_path=cnn_path, fs=250.0)
        print("✅ Motor Híbrido cargado.\n")
    except Exception as e:
        print(f"❌ Error cargando modelos: {e}")
        return

    # Tabla de resultados en memoria
    summary = []
    
    print(f"{'CASE':<15} | {'EXP':<8} | {'RES':<8} | {'SCORE':<5} | {'QRS':<5} | {'VERDICT'}")
    print("-" * 80)

    for db, rec, expected in TEST_BATTERY:
        case_name = f"{db}/{rec}"
        
        try:
            ecg, fs_in = load_record(db, rec)
        except Exception:
            print(f"{case_name:<15} | {expected:<8} | SKIPPED  | N/A   | N/A   | ⚠️ NO FILE")
            continue

        t_centers, win_list = generate_windows(ecg, fs_in)
        state = V8State()
        
        # Variables para métricas del episodio
        max_score = 0
        shocks_fired = 0
        qrs_values = []
        
        # CSV individual para debug
        csv_path = OUT_DIR / f"{db}_{rec}_v8.csv"
        
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "p_ens", "score", "qrs_ms", "decision", "expected"])
            
            for t, win_raw in zip(t_centers, win_list):
                try:
                    # 1. Feature Extraction (QRS)
                    qrs_val = _simple_qrs_width_estimate(win_raw, fs_in)
                    qrs_values.append(qrs_val)
                    
                    # 2. Brain Inferencia
                    probs = brain.infer_window(win_raw, fs_in)
                    win_250 = brain._resample_to_fs(win_raw, fs_in)
                    
                    # 3. Engine V8 (Pasando QRS)
                    decision, state, dbg = v8_step(
                        ecg_250=win_250,
                        fs=brain.fs,
                        probs=probs,
                        state=state,
                        qrs_ms=qrs_val
                    )
                    
                    # Métricas
                    score = dbg.get("score", 0)
                    if score > max_score: max_score = score
                    if decision == "SHOCK_ADVISED": shocks_fired += 1
                    
                    # Guardar fila
                    writer.writerow([
                        f"{t:.1f}", 
                        f"{probs.get('p_ens',0):.3f}", 
                        int(score), 
                        int(qrs_val), 
                        decision, 
                        expected
                    ])
                    
                except Exception:
                    continue

        # --- EVALUACIÓN FINAL DEL EPISODIO ---
        avg_qrs = np.mean(qrs_values) if qrs_values else 0.0
        result_str = "SHOCK" if shocks_fired > 0 else "NO_SHOCK"
        
        # Criterio de Éxito
        is_success = False
        if expected == "SHOCK" and shocks_fired > 0: is_success = True
        elif expected == "NO_SHOCK" and shocks_fired == 0: is_success = True
            
        icon = "✅ PASS" if is_success else "❌ FAIL"
        
        print(f"{case_name:<15} | {expected:<8} | {result_str:<8} ({shocks_fired}) | {int(max_score):<5} | {int(avg_qrs):<5} | {icon}")
        
        summary.append({"type": expected, "success": is_success})

    # --- INFORME FINAL ---
    print("\n" + "="*35)
    print("📊 INFORME DE CERTIFICACIÓN V8")
    print("="*35)
    
    shock_cases = [x for x in summary if x["type"] == "SHOCK"]
    noshock_cases = [x for x in summary if x["type"] == "NO_SHOCK"]
    
    sens_ok = sum(1 for x in shock_cases if x["success"])
    spec_ok = sum(1 for x in noshock_cases if x["success"])
    
    print(f"SENSIBILIDAD (SHOCK): {sens_ok}/{len(shock_cases)}")
    if len(shock_cases) > 0:
        print(f"   -> {(sens_ok/len(shock_cases))*100:.1f}%")
        
    print(f"ESPECIFICIDAD (SANO): {spec_ok}/{len(noshock_cases)}")
    if len(noshock_cases) > 0:
        print(f"   -> {(spec_ok/len(noshock_cases))*100:.1f}%")
        
    print("="*35)

if __name__ == "__main__":
    main()