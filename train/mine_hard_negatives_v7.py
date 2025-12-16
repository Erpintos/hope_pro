#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations  # <--- ESTA PRIMERO

print("🟢 INICIANDO SCRIPT DE MINERÍA...") # <--- ESTO DESPUÉS

import sys
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import wfdb
import scipy.signal
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# --- CONFIGURACIÓN ---
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dea_core.extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7
except ImportError:
    print("❌ Error importando extractor V7. Verifica dea_core/extractor_features_v7.py")
    sys.exit(1)

# Ajusta tu ruta raíz de datos
DB_ROOT = Path("/Users/santiagopintospeleteiro/Documents/Proyecto/hope_pro/data/physionet")

# MAPEO DE CARPETAS
DB_MAP = {
    "MITBIH": "mitdb", "AFDB": "afdb", "VFDB": "vfdb",
    "EDB": "edb", "LTAFDB": "ltafdb", "SDDB": "sddb",
}

# 🎯 OBJETIVOS DE MINERÍA
TARGETS = [
    ("MITBIH", "200"), ("MITBIH", "201"), ("MITBIH", "202"), ("MITBIH", "203"),
    ("MITBIH", "208"), ("MITBIH", "209"), ("MITBIH", "210"),
    ("MITBIH", "106"), ("MITBIH", "108"), ("MITBIH", "109"), ("MITBIH", "118"),
    ("AFDB", "ALL"),   
    ("EDB", "ALL"),    
    ("LTAFDB", "ALL")  
]

# VARIABLE GLOBAL PARA WORKERS
rf_model_worker = None

# ---------------------------------------------------------
# FUNCIONES DE CARGA
# ---------------------------------------------------------
def get_all_records(db_name):
    folder = DB_MAP.get(db_name, db_name.lower())
    base_dir = DB_ROOT / folder
    # Busca recursivamente
    recs = list(base_dir.rglob("*.hea"))
    return sorted(list(set([r.stem for r in recs])))

def find_record_path(db, record):
    folder = DB_MAP.get(db, db.lower())
    base_dir = DB_ROOT / folder
    
    candidates = list(base_dir.rglob(f"{record}.hea"))
    if candidates:
        return candidates[0].with_suffix("")
    return None

# ---------------------------------------------------------
# WORKER
# ---------------------------------------------------------
def init_worker(rf_path):
    global rf_model_worker
    try:
        bundle = joblib.load(rf_path)
        if isinstance(bundle, dict):
            rf_model_worker = bundle.get("rf") or bundle.get("model")
        else:
            rf_model_worker = bundle
    except Exception as e:
        print(f"❌ Worker error carga modelo: {e}")

def process_record_task(task_data):
    db, rec, min_p = task_data
    global rf_model_worker
    
    if rf_model_worker is None: return [], []

    found_feats = []
    found_scores = []
    
    path = find_record_path(db, rec)
    if not path: return [], []
    
    try:
        sig, fields = wfdb.rdsamp(str(path), channels=[0])
        sig = sig[:, 0].astype(np.float32)
        fs_orig = fields['fs']
        
        fs_target = 250.0
        if abs(fs_orig - fs_target) > 1.0:
            num = int(len(sig) * fs_target / fs_orig)
            sig = scipy.signal.resample(sig, num)
            
        win_len = int(8.0 * fs_target)
        step = int(2.0 * fs_target)
        
        batch_feats = []
        
        for start in range(0, len(sig) - win_len, step):
            segment = sig[start : start + win_len]
            if np.std(segment) < 1e-6: continue
            
            f, _ = compute_features_v7(segment, fs_target)
            if np.all(np.isfinite(f)):
                batch_feats.append(f)
        
        if not batch_feats: return [], []
        
        X_arr = np.array(batch_feats)
        probs = rf_model_worker.predict_proba(X_arr)[:, 1]
        
        mask = probs > min_p
        if np.any(mask):
            found_feats.extend(X_arr[mask])
            found_scores.extend(probs[mask])
            
    except Exception:
        pass
        
    return found_feats, found_scores

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rf", default="train/models/pintos_shock_v7_multibase_rf.joblib")
    parser.add_argument("--out", default="hard_negatives_v7_direct.npz")
    parser.add_argument("--top_k", type=int, default=50000)
    parser.add_argument("--min_p", type=float, default=0.05)
    args = parser.parse_args()

    print(f"🚀 MINERÍA DIRECTA V7 (TURBO)")
    print(f"🧠 RF Scout: {args.rf}")

    if not Path(args.rf).exists():
        print(f"❌ No existe el modelo: {args.rf}")
        return

    print("📋 Generando lista de tareas...")
    tasks = []
    for db, rec in TARGETS:
        if rec == "ALL":
            try:
                recs = get_all_records(db)
                for r in recs: tasks.append((db, r, args.min_p))
            except Exception as e:
                print(f"   ⚠️ Error listando {db}: {e}")
        else:
            tasks.append((db, rec, args.min_p))
            
    print(f"🔥 {len(tasks)} registros en cola.")
    
    all_feats = []
    all_scores = []
    
    workers = max(1, os.cpu_count() - 1)
    print(f"⚙️  Usando {workers} núcleos...")
    
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(args.rf,)) as ex:
        futures = [ex.submit(process_record_task, t) for t in tasks]
        
        for f in tqdm(as_completed(futures), total=len(futures), unit="rec"):
            feats, scores = f.result()
            if feats:
                all_feats.extend(feats)
                all_scores.extend(scores)

    n_found = len(all_scores)
    print(f"\n🔍 Total Candidatos: {n_found}")
    
    if n_found == 0:
        print("⚠️ Nada encontrado.")
        return

    scores = np.array(all_scores)
    feats = np.array(all_feats)
    
    idx = np.argsort(scores)[::-1]
    top_k = min(args.top_k, n_found)
    
    X_hard = feats[idx[:top_k]]
    y_hard = np.zeros(top_k, dtype=int)
    p_hard = scores[idx[:top_k]]

    print(f"💎 TOP-{top_k} seleccionados.")
    print(f"   Peor error: {p_hard[0]:.4f}")
    print(f"   Media error: {np.mean(p_hard):.4f}")

    np.savez_compressed(args.out, X=X_hard, y=y_hard, feature_names=FEATURE_NAMES_V7)
    print(f"💾 Guardado en: {args.out}")

if __name__ == "__main__":
    main()