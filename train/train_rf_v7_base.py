#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_rf_v7_base.py
-------------------
Entrena el Random Forest V7 BASE usando las 24 features del extractor V7.

Entrada:
    shock_features_v7_global_balanced.npz  (200k + 200k)

Salida:
    train/models/pintos_shock_v7_multibase_rf.joblib
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
import joblib

# --- FIX de ruta interna ---
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ---------------------------

NPZ_PATH = ROOT / "shock_features_v7_global_balanced.npz"
OUT_MODEL = ROOT / "train" / "models" / "pintos_shock_v7_multibase_rf.joblib"


def main():

    print(f"📂 Cargando NPZ V7: {NPZ_PATH}")
    if not NPZ_PATH.exists():
        raise FileNotFoundError(f"NPZ no encontrado: {NPZ_PATH}")

    data = np.load(NPZ_PATH, allow_pickle=True)
    X = data["X"]
    y = data["y"]

    print(f"   X shape = {X.shape}  (esperado: 400000, 24)")
    print(f"   y shape = {y.shape}")

    # -------------------------
    # Split
    # -------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"   Train: X={X_train.shape}, y={y_train.shape}")
    print(f"   Val  : X={X_val.shape},  y={y_val.shape}")

    # -------------------------
    # Entrenar RF Turbo
    # -------------------------
    print("🚀 Entrenando Random Forest V7 BASE...")

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,             # TURBO ON → todos los cores
        random_state=42,
        class_weight="balanced_subsample",
        verbose=1,
    )

    rf.fit(X_train, y_train)

    # -------------------------
    # Evaluación
    # -------------------------
    print("📊 Evaluando VALIDACIÓN...")

    y_pred = rf.predict(X_val)
    y_proba = rf.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(y_val, y_proba)
    print(f"   AUC val: {auc:.5f}")

    print("   Matriz de confusión:")
    print(confusion_matrix(y_val, y_pred))

    print("   Classification report:")
    print(classification_report(y_val, y_pred, digits=4))

    # -------------------------
    # Guardar
    # -------------------------
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, OUT_MODEL)

    print(f"✅ RF V7 BASE guardado en: {OUT_MODEL}")


if __name__ == "__main__":
    main()