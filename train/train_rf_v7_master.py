#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_rf_v7_master.py
---------------------
MASTER RF V7.1

Combina:
- Base V7 balanceado:  shock_features_v7_global_balanced.npz
    · 200k NO_SHOCK  (0)
    · 200k SHOCK     (1)
- Hard Negatives:     hard_negatives_v7_direct.npz
    · ~50k NO_SHOCK muy difíciles (p_shock alta)

Entrena un RandomForest más duro contra falsos positivos.
"""

from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# --- RUTAS ---
ROOT = Path(__file__).resolve().parent.parent
NPZ_BASE = ROOT / "shock_features_v7_global_balanced.npz"
NPZ_HARD = ROOT / "hard_negatives_v7_direct.npz"
OUT_MODEL = ROOT / "train" / "models" / "pintos_shock_v7_rf_master.joblib"


def main():
    print("🏗️ Entrenando RF MASTER V7.1 (base + hard negatives)")
    print(f"   📂 Base V7 : {NPZ_BASE}")
    print(f"   📂 Hard V7 : {NPZ_HARD}")
    print(f"   💾 Salida  : {OUT_MODEL}")

    if not NPZ_BASE.exists():
        raise FileNotFoundError(f"❌ No encuentro NPZ base: {NPZ_BASE}")
    if not NPZ_HARD.exists():
        raise FileNotFoundError(f"❌ No encuentro NPZ de hard negatives: {NPZ_HARD}")

    # 1) Cargar base
    base = np.load(NPZ_BASE, allow_pickle=True)
    X_base = base["X"]
    y_base = base["y"]

    print(f"\n📊 BASE V7")
    print(f"   X_base: {X_base.shape}")
    print(f"   y_base: {y_base.shape}")
    print(f"   Clases base: 0={int((y_base==0).sum())}, 1={int((y_base==1).sum())}")

    # 2) Cargar hard negatives
    hard = np.load(NPZ_HARD, allow_pickle=True)
    X_hard = hard["X"]
    y_hard = hard["y"]

    print(f"\n🥊 HARD NEGATIVES")
    print(f"   X_hard: {X_hard.shape}")
    print(f"   y_hard: {y_hard.shape}")
    print(f"   Clases hard: 0={int((y_hard==0).sum())}, 1={int((y_hard==1).sum())}")

    # 3) Combinar
    X = np.concatenate([X_base, X_hard], axis=0)
    y = np.concatenate([y_base, y_hard], axis=0)

    print(f"\n🧱 DATASET COMBINADO MASTER")
    print(f"   X_total: {X.shape}")
    print(f"   y_total: {y.shape}")
    print(f"   Clases totales: 0={int((y==0).sum())}, 1={int((y==1).sum())}")

    # 4) Split train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"\n📦 SPLIT")
    print(f"   Train: X={X_train.shape}, y={y_train.shape}")
    print(f"   Val  : X={X_val.shape},  y={y_val.shape}")

    # 5) RF MASTER (TURBO: n_jobs = cpu_count - 1)
    workers = max(1, (os.cpu_count() or 2) - 1)
    print(f"\n🚀 Entrenando RandomForest MASTER V7.1 con {workers} núcleos...")

    rf = RandomForestClassifier(
        n_estimators=700,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=workers,
        random_state=42,
        class_weight="balanced_subsample",
        verbose=1,
    )

    rf.fit(X_train, y_train)

    # 6) Evaluación
    print("\n📊 VALIDACIÓN MASTER V7.1")

    y_val_pred = rf.predict(X_val)
    y_val_proba = rf.predict_proba(X_val)[:, 1]

    try:
        auc_val = roc_auc_score(y_val, y_val_proba)
    except Exception:
        auc_val = float("nan")

    print(f"   AUC val: {auc_val:.5f}")
    print("   Matriz de confusión (val):")
    print(confusion_matrix(y_val, y_val_pred))
    print("   Classification report (val):")
    print(classification_report(y_val, y_val_pred, digits=4))

    # 7) Guardar modelo
    OUT_MODEL.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(rf, OUT_MODEL)
    print(f"\n✅ RF MASTER V7.1 guardado en: {OUT_MODEL}")


if __name__ == "__main__":
    main()