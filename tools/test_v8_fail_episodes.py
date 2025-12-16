#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import wfdb
from tqdm import tqdm

# ================== ROOT & IMPORTS ==================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Importamos las clases necesarias
from dea_core.engine_v7.brain import PintosBrain # type: ignore
from dea_core.engine_v8.rules import V8Inputs, pintos_v8_decision # type: ignore

# Definimos rutas globales
PHYSIONET_ROOT = ROOT / "data" / "physionet"
FS_TARGET = 250.0

# Rutas de modelos (Globales para que los workers las vean)
RF_PATH = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v8_cnn_finetuned.keras"


# ================== UTILIDADES ==================

def compute_df_and_power_fast(sig_window: np.ndarray) -> tuple[float, float]:
    n = len(sig_window)
    if n < 8: return 0.0, 0.0
    sig = sig_window - np.mean(sig_window)
    window = np.hanning(n).astype(np.float32)
    sig_w = sig * window
    fft = np.fft.rfft(sig_w)
    freqs = np.fft.rfftfreq(n, d=1.0 / FS_TARGET)
    mag2 = np.abs(fft) ** 2
    
    valid_mask = freqs > 0.0
    if not valid_mask.any(): return 0.0, 0.0
    
    freqs_valid = freqs[valid_mask]
    mag2_valid = mag2[valid_mask]
    
    idx_peak = np.argmax(mag2_valid)
    df_hz = float(freqs_valid[idx_peak])
    
    total_power = np.sum(mag2_valid) + 1e-12
    band_mask = (freqs_valid >= 4.0) & (freqs_valid <= 10.0)
    
    if band_mask.any():
        spec_power = np.sum(mag2_valid[band_mask]) / total_power
    else:
        spec_power = 0.0
        
    return df_hz, spec_power

def resample_entire_signal(sig: np.ndarray, fs_in: float) -> np.ndarray:
    if abs(fs_in - FS_TARGET) < 1.0: return sig
    new_len = int(len(sig) * FS_TARGET / fs_in)
    return np.asanyarray(np.real(np.fft.irfft(np.fft.rfft(sig), n=new_len)), dtype=np.float32)

def load_physionet_record_local(db: str, rec: str) -> tuple[np.ndarray, float]:
    db_dir = PHYSIONET_ROOT / db
    rec_path = db_dir / rec
    rec_prefix = str(rec_path)
    try:
        sig, meta = wfdb.rdsamp(rec_prefix)
        sig_out = sig[:, 0].astype(np.float32)
        fs = float(meta["fs"])
        return sig_out, fs
    except Exception as e:
        raise IOError(f"Error cargando {db}/{rec}: {e}")

# ================== WORKER (El proceso hijo) ==================

def process_single_episode_worker(args):
    """
    Procesa UN episodio y genera un CSV detallado.
    """
    db, rec, out_dir = args
    
    try:
        # Cargar cerebro con las rutas globales
        local_brain = PintosBrain(
            rf_path=RF_PATH,
            cnn_path=CNN_PATH,
            fs=FS_TARGET,
            alpha_rf=0.70,
            alpha_cnn=0.30,
        )
        
        sig_raw, fs = load_physionet_record_local(db, rec)
        sig_250_full = resample_entire_signal(sig_raw, fs)
        
        win_s, step_s = 8.0, 2.0
        win_n_raw = int(win_s * fs)
        step_n_raw = int(step_s * fs)
        win_n_250 = int(win_s * FS_TARGET)
        step_n_250 = int(step_s * FS_TARGET)
        n_samples_raw = len(sig_raw)
        
        rows = []
        idx_raw = 0
        idx_250 = 0
        
        while idx_raw + win_n_raw <= n_samples_raw:
            seg_raw = sig_raw[idx_raw : idx_raw + win_n_raw]
            t0 = idx_raw / fs

            if idx_250 + win_n_250 > len(sig_250_full): break
            seg_250 = sig_250_full[idx_250 : idx_250 + win_n_250]

            # Inferencia
            out = local_brain.infer_window(seg_raw, fs)
            p_rf = float(out["p_rf"])
            p_cnn = float(out["p_cnn"])
            p_ens = float(out["p_ens"])
            
            # Espectro
            df_hz, spec_power = compute_df_and_power_fast(seg_250)
            amp_ptp_mV = float(np.max(seg_raw) - np.min(seg_raw))

            # Reglas V8
            v8_in = V8Inputs(
                t0=t0, p_rf=p_rf, p_cnn=p_cnn, p_ens=p_ens,
                df_hz=df_hz, spec_power=spec_power,
                instability_score=0.0, sqi=1.0, rcp_suspected=False
            )

            decision_enum, debug_info = pintos_v8_decision(v8_in)
            
            # Guardamos datos clave para debug
            rows.append([
                f"{t0:.2f}", 
                f"{p_rf:.4f}", 
                f"{p_cnn:.4f}", 
                f"{p_ens:.4f}",
                f"{debug_info.get('score_total', 0.0):.1f}", 
                f"{df_hz:.2f}",
                f"{spec_power:.2f}", 
                f"{amp_ptp_mV:.3f}", 
                f"{0.0:.2f}",
                decision_enum.name,
                1 if debug_info.get("veto_active") else 0,
                debug_info.get("veto_reason", "")
            ])
            
            idx_raw += step_n_raw
            idx_250 += step_n_250

        # Guardar CSV
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / f"{db}_{rec}_v8.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_sec", "p_rf", "p_cnn", "p_ens", "score_total", 
                        "df_hz", "spec_power", "amp_mV", "instability", 
                        "decision", "veto", "veto_reason"])
            w.writerows(rows)
            
        return f"✅ {db}/{rec}"
        
    except Exception as e:
        return f"❌ Error {db}/{rec}: {e}"

# ================== MAIN ==================

# Lista corregida sin duplicados
FAIL_EPISODES: list[tuple[str, str]] = [
    ("qtdb", "sel30"),
    ("qtdb", "sel44"),
    ("qtdb", "sele0603"),
    ("qtdb", "sele0612"),
    ("qtdb", "sel35"),
    ("qtdb", "sele0210"),
    ("qtdb", "sele0411"),
    ("qtdb", "sele0607"),
    ("qtdb", "sel14046"),
    ("qtdb", "sel221"),
]

def main():
    out_dir = ROOT / "debug_v8" / "fail_episodes"
    
    tasks = [(db, rec, out_dir) for db, rec in FAIL_EPISODES]
    MAX_WORKERS = 4 

    print(f"🚀 Iniciando análisis DETALLADO ({MAX_WORKERS} núcleos) de {len(tasks)} episodios.")
    print(f"📂 Resultados CSV en: {out_dir}\n")
    
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(tqdm(executor.map(process_single_episode_worker, tasks), total=len(tasks), unit="ep"))

    errors = [r for r in results if "❌" in r]
    if errors:
        print("\n⚠️ Errores encontrados:")
        for err in errors: print(err)

    print("\n✅ DEBUG V8 finalizado.")

if __name__ == "__main__":
    main()
