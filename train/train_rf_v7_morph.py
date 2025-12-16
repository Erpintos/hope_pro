#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import os
from pathlib import Path
import time  # Para medir lo que tarda

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib
from joblib import parallel_backend  # <--- IMPORTANTE PARA EL TURBO

def main():
    root = Path(__file__).resolve().parents[1]
    data_path = (root / "train" / "shock_features_v7_global_morph.npz").resolve()
    out_path  = (root / "train" / "models" / "pintos_shock_v7_rf_morph.joblib").resolve()
    
    print(f"📂 Cargando dataset: {data_path}")
    d = np.load(data_path, allow_pickle=True)
    
    # --- TURBO OPTIMIZACIÓN 1: Memoria Contigua ---
    # Convertimos a Fortran Array para que Sklearn no tenga que copiar datos internamente.
    # Esto acelera drásticamente el acceso a memoria en los árboles.
    print("⚡ Optimizando estructura de memoria (asfortranarray)...")
    X = np.asfortranarray(d["X"].astype(np.float32))
    y = d["y"].astype(np.int8)

    print(f"   X: {X.shape}, y: {y.shape}")
    
    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    print(f"🧠 Entrenando RF V7 + morph (n_jobs={n_jobs}, backend='threading')...")

    # --- TURBO OPTIMIZACIÓN 2: Pesos Balanceados Globales ---
    # 'balanced_subsample' calcula pesos 500 veces (por cada árbol). 
    # 'balanced' lo hace 1 vez. En datasets grandes, la diferencia de rendimiento es brutal
    # y el impacto en calidad es despreciable.
    
    rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    n_jobs=n_jobs,
    class_weight="balanced",
    random_state=42,
    verbose=1,
)

    start_time = time.time()

    # --- TURBO OPTIMIZACIÓN 3: Backend de Hilos ---
    # 'loky' (default) copia el dataset a cada proceso (lento en RAM).
    # 'threading' comparte memoria (instantáneo) y funciona bien porque RF libera el GIL.
    with parallel_backend('threading', n_jobs=n_jobs):
        rf.fit(X, y)

    elapsed = time.time() - start_time
    print(f"⏱️ Tiempo de entrenamiento: {elapsed:.2f} segundos")

    # AUC rápido
    try:
        # Usamos threading también para la predicción
        with parallel_backend('threading', n_jobs=n_jobs):
            p = rf.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, p)
        print(f"   AUC (train sanity check): {auc:.6f}")
    except Exception as e:
        print(f"   ⚠️ No se pudo calcular AUC: {e}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"rf": rf}, out_path)
    print(f"💾 RF V7 morph guardado en: {out_path}")
    print("✅ Entrenamiento TURBO completado.")

if __name__ == "__main__":
    main()