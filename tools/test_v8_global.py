#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCRIPT DE TEST GLOBAL V8 - VISUALIZACIÓN LIMPIA
Ubicación: hope_pro/tools/test_v8_global.py
"""

from __future__ import annotations

import sys
import multiprocessing as mp
import numpy as np
import wfdb
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# ================== 0. SILENCIAR RUIDO (WARNINGS) ==================
# Esto elimina los mensajes de "Mean of empty slice" y "div by zero"
warnings.filterwarnings("ignore")
np.seterr(all='ignore')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Silencia logs de TensorFlow

# ================== 1. CONFIGURACIÓN ==================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))

# Clases
from dea_core.engine_v7.brain import PintosBrain # type: ignore
from dea_core.engine_v8.rules import V8Inputs # type: ignore
from dea_core.engine_v8.production import PintosV8ProductionEngine # type: ignore

PHYSIONET_ROOT = ROOT / "data" / "physionet"

# MODELOS
RF_PATH = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v8_cnn_finetuned.keras"

DB_LIST = ["nsrdb", "fantasia", "qtdb", "cudb", "incartdb", "mitdb", "vfdb", "edb", "sddb"]

FS_TARGET = 250.0
WIN_SEC = 8.0
STEP_SEC = 2.0

# Usamos todos los núcleos disponibles
N_WORKERS = max(1, mp.cpu_count())

# ================== 2. UTILIDADES ==================

def compute_df_and_power_safe(sig_window: np.ndarray) -> tuple[float, float]:
    n = len(sig_window)
    if n < 8: return 0.0, 0.0

    sig = sig_window - np.mean(sig_window)
    # Verificación extra para evitar warnings de numpy
    if np.max(np.abs(sig)) < 1e-6: return 0.0, 0.0

    window = np.hanning(n).astype(np.float32)
    sig_w = sig * window
    
    # FFT
    try:
        fft = np.fft.rfft(sig_w)
        mag2 = np.abs(fft) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / FS_TARGET)
        
        valid_mask = (freqs > 0.0) & (mag2 > 1e-12)
        if not np.any(valid_mask): return 0.0, 0.0

        freqs_v = freqs[valid_mask]
        mag2_v = mag2[valid_mask]
        
        idx = np.argmax(mag2_v)
        df_hz = float(freqs_v[idx])

        total_power = np.sum(mag2_v)
        if total_power < 1e-12: return df_hz, 0.0

        band_mask = (freqs_v >= 4.0) & (freqs_v <= 10.0)
        spec_power = np.sum(mag2_v[band_mask]) / total_power
        
        return df_hz, spec_power
    except:
        return 0.0, 0.0

def resample_turbo(sig: np.ndarray, fs_in: float) -> np.ndarray:
    if abs(fs_in - FS_TARGET) < 1.0: return sig
    try:
        new_len = int(len(sig) * FS_TARGET / fs_in)
        return np.real(np.fft.irfft(np.fft.rfft(sig), n=new_len)).astype(np.float32)
    except:
        return sig # Fallback seguro

# ================== 3. WORKER ==================

def process_episode(args):
    db, rec = args
    # Formatear nombre bonito para imprimir (Ej: MITDB207)
    nice_name = f"{db.upper()}/{rec}"
    
    try:
        path = str(PHYSIONET_ROOT / db / rec)
        sig, meta = wfdb.rdsamp(path)
        sig_raw = sig[:, 0].astype(np.float32)
        fs = float(meta["fs"])
    except:
        return f"{nice_name} ERROR_LOAD"

    try:
        brain = PintosBrain(rf_path=RF_PATH, cnn_path=CNN_PATH, fs=FS_TARGET, alpha_rf=0.70, alpha_cnn=0.30)
    except:
        return f"{nice_name} ERROR_MODEL"

    engine = PintosV8ProductionEngine(required_windows=5)

    sig_250 = resample_turbo(sig_raw, fs)
    win_raw = int(WIN_SEC * fs); step_raw = int(STEP_SEC * fs)
    win_250 = int(WIN_SEC * FS_TARGET); step_250 = int(STEP_SEC * FS_TARGET)
    
    idx_r = 0; idx_2 = 0
    
    while idx_r + win_raw <= len(sig_raw):
        if idx_2 + win_250 > len(sig_250): break
        
        seg_raw = sig_raw[idx_r : idx_r + win_raw]
        seg_250 = sig_250[idx_2 : idx_2 + win_250]
        
        try:
            out = brain.infer_window(seg_raw, fs)
            df, sp = compute_df_and_power_safe(seg_250)
            
            v8_in = V8Inputs(
                t0=0, 
                p_rf=float(out["p_rf"]), 
                p_cnn=float(out["p_cnn"]), 
                p_ens=float(out["p_ens"]), 
                df_hz=df, 
                spec_power=sp
            )
            
            status = engine.process_window(v8_in)
            
            if status == "SHOCK_ADVISED":
                return f"{nice_name} SHOCK"
                
        except:
            pass # Si falla una ventana, saltamos a la siguiente
        
        idx_r += step_raw; idx_2 += step_250

    return f"{nice_name} NO SHOCK"

# ================== 4. MAIN ==================

def main():
    if not CNN_PATH.exists():
        print("❌ ERROR: No encuentro el modelo CNN V8.")
        return

    # 1. Buscar episodios
    tasks = []
    for db in DB_LIST:
        dpath = PHYSIONET_ROOT / db
        if dpath.exists():
            for r in dpath.glob("*.dat"): tasks.append((db, r.stem))
    
    print(f"🚀 INICIANDO TEST FINAL ({len(tasks)} episodios)")
    print("-" * 30)

    # 2. Ejecutar y Mostrar en Tiempo Real
    # Usamos 'map' para iterar los resultados a medida que salen
    with ProcessPoolExecutor(max_workers=N_WORKERS) as exc:
        for result_str in exc.map(process_episode, tasks):
            # IMPRESIÓN DIRECTA
            print(result_str)
            # Forzar vaciado de buffer para verlo al instante
            sys.stdout.flush()

    print("-" * 30)
    print("✅ FINALIZADO")

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()