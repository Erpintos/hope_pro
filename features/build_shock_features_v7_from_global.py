#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_shock_features_v7_turbo.py
---------------------------------------
Versión OPTIMIZADA (BATCH PROCESSING).
Agrupa por registro para minimizar I/O de disco.
"""

from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
import wfdb
from pathlib import Path
import sys
import multiprocessing as mp
import os

# --- ROOT del proyecto ---
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7

# Dónde buscar las bases WFDB
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path.home() / "ecg_bases" / "physionet.org" / "files",
]

# ---------------------------------------------------------
# Helpers de ruta
# ---------------------------------------------------------
def _find_record_path(db: str, record: str) -> Path | None:
    db = str(db).lower().strip()
    record = str(record).strip()
    candidates = []
    for base in PHYSIONET_DIRS:
        candidates.append(base / db / record)
        candidates.append(base / db / "1.0.0" / record)
    for c in candidates:
        if c.with_suffix(".hea").exists():
            return c
    return None

# ---------------------------------------------------------
# Worker: Procesa UN REGISTRO completo (muchas ventanas)
# ---------------------------------------------------------
def worker_process_record_batch(args):
    """
    args = (db, record, list_of_windows)
    list_of_windows = [(start_sec, end_sec, label), ...]
    
    Carga la señal UNA VEZ y extrae todas las ventanas en memoria.
    """
    db, record, windows = args
    results = [] 
    # results estructura: list of (status, label, feats)
    
    path = _find_record_path(db, record)
    if path is None:
        # Si falla la carga, marcamos todas como missing
        return [("missing", w[2], None) for w in windows]

    try:
        # Cargar SEÑAL COMPLETA una sola vez
        # Optimización: Leemos solo canal 0
        sig, meta = wfdb.rdsamp(str(path), channels=[0])
        fs = float(meta["fs"])
        full_sig = sig[:, 0].astype(np.float32)
        total_len = len(full_sig)
    except Exception:
        return [("missing", w[2], None) for w in windows]

    # Procesar ventanas en memoria (RÁPIDO)
    for (start, end, label) in windows:
        i1 = int(start * fs)
        i2 = int(end * fs)
        
        # Validaciones de índices
        if i1 < 0: i1 = 0
        if i2 > total_len: i2 = total_len
        
        if i2 <= i1:
            results.append(("feat_err", label, None))
            continue
            
        window_sig = full_sig[i1:i2]
        
        # Validación long mínima (ej. al menos 90% de lo esperado)
        # Opcional, pero recomendable para evitar ventanas de 0.1s al final
        expected_len = int((end - start) * fs)
        if len(window_sig) < expected_len * 0.9: 
             results.append(("feat_err", label, None))
             continue

        try:
            feats, _ = compute_features_v7(window_sig, fs)
            
            # Validar features
            if (feats is None or 
                feats.shape[0] != len(FEATURE_NAMES_V7) or 
                not np.all(np.isfinite(feats))):
                results.append(("feat_err", label, None))
            else:
                results.append(("ok", label, feats.astype(np.float32)))
                
        except Exception:
            results.append(("feat_err", label, None))

    return results

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Ruta al CSV de ventanas")
    parser.add_argument("--out", required=True, help="Ruta de salida .npz")
    parser.add_argument("--max_per_class", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    csv_path = (ROOT / args.csv).resolve()
    out_path = (ROOT / args.out).resolve()
    max_per_class = int(args.max_per_class)

    print(f"📂 CSV entrada: {csv_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"No existe CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    
    # Detectar columna label
    label_col = None
    for c in ["label", "y", "shock", "is_shock"]:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        raise ValueError("No encuentro columna de etiqueta.")

    print(f"🚀 Modo SUPER TURBO (Batch por Registro) activado")
    print(f"🎯 Max por clase: {max_per_class}")
    
    # 1. Agrupar por DB y RECORD
    print("📦 Agrupando ventanas por registro...")
    grouped = df.groupby(['db', 'record'])
    
    # Preparar tareas
    tasks = []
    for (db, record), group in grouped:
        # Extraemos lista de tuplas (start, end, label)
        # Es mucho más rápido pasar listas simples que dataframes al worker
        windows = list(zip(group['start_sec'], group['end_sec'], group[label_col]))
        tasks.append((db, record, windows))
        
    print(f"📊 Total registros únicos a procesar: {len(tasks)}")
    
    n_workers = args.workers if args.workers > 0 else max(1, mp.cpu_count() - 1)
    print(f"🔥 Lanzando {n_workers} workers...")

    rows_no = []
    rows_yes = []
    missing = 0
    feat_err = 0
    processed_windows = 0
    
    # Multiprocessing
    # chunksize=1 está bien aquí porque cada tarea es PESADA (muchas ventanas)
    with mp.Pool(processes=n_workers) as pool:
        for batch_results in pool.imap_unordered(worker_process_record_batch, tasks, chunksize=1):
            
            for status, label, feats in batch_results:
                processed_windows += 1
                
                if status == "ok":
                    if label == 0:
                        if len(rows_no) < max_per_class:
                            rows_no.append(feats)
                    else:
                        if len(rows_yes) < max_per_class:
                            rows_yes.append(feats)
                elif status == "missing":
                    missing += 1
                elif status == "feat_err":
                    feat_err += 1
            
            # Log de progreso
            if processed_windows % 50000 == 0:
                print(f"  · Ventanas: {processed_windows} | "
                      f"NO: {len(rows_no)} | YES: {len(rows_yes)}")

            # Parada temprana (Optimización opcional)
            # Solo paramos si ya tenemos suficiente de ambos
            if len(rows_no) >= max_per_class and len(rows_yes) >= max_per_class:
                print("✅ Cupo completado. Deteniendo pool...")
                pool.terminate()
                break

    # ---------------------------------------------------------
    # Balance final y Guardado
    # ---------------------------------------------------------
    print("\n📊 Resumen final")
    print(f"   NO_SHOCK = {len(rows_no)}")
    print(f"   SHOCK    = {len(rows_yes)}")
    print(f"   Errores  = {missing + feat_err}")

    if len(rows_no) == 0:
        print("⚠️ Cuidado: 0 ejemplos NO_SHOCK")
    if len(rows_yes) == 0:
        print("⚠️ Cuidado: 0 ejemplos SHOCK")

    # Recortar al mínimo común o al max
    N = min(len(rows_no), len(rows_yes), max_per_class)
    
    # Si quieres dataset perfectamente balanceado:
    final_no = rows_no[:N]
    final_yes = rows_yes[:N]
    
    if N > 0:
        X = np.vstack([final_no, final_yes])
        y = np.array([0] * N + [1] * N, dtype=np.int8)
    else:
        X = np.zeros((0, 24))
        y = np.zeros((0,))

    print(f"   Dataset final balanceado: {N} por clase (Total {N*2})")
    np.savez_compressed(out_path, X=X, y=y, features=np.array(FEATURE_NAMES_V7))
    print(f"\n✅ Guardado en: {out_path}")

if __name__ == "__main__":
    main()