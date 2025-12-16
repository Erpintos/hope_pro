#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_rf_v7_hnm.py
------------------
Random Forest V7.1 con Hard Negative Mining.

- Carga el dataset base balanceado:
    shock_features_v7_global_balanced.npz  (200k NO_SHOCK + 200k SHOCK)

- Carga los negativos difíciles:
    hard_negatives_v7.npz  (solo clase 0, p(shock) alta según RF V7)

- Combina ambos:
    X_total = X_base + X_hard
    y_total = y_base + y_hard

- Entrena un RF nuevo, más duro contra falsos positivos.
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
from pathlib import Path
import sys

# --- FIX DE RUTA PARA QUE PYTHON ENCUENTRE dea_core SIEMPRE ---
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ---------------------------------------------------------------

# -------------------------------------------------------------------
# RUTAS
# -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NPZ_BASE = ROOT / "shock_features_v7_global_balanced.npz"
NPZ_HARD = ROOT / "hard_negatives_v7.npz"
OUT_MODEL = ROOT / "train" / "models" / "pintos_shock_v7_rf_hnm.joblib"


def main():
    print(f"📂 Base V7 balanceado : {NPZ_BASE}")
    print(f"📂 Hard negatives V7   : {NPZ_HARD}")
    print(f"💾 Modelo salida RF V7.1: {OUT_MODEL}")

    if not NPZ_BASE.exists():
        raise FileNotFoundError(f"No encuentro NPZ base: {NPZ_BASE}")
    if not NPZ_HARD.exists():
        raise FileNotFoundError(f"No encuentro NPZ de hard negatives: {NPZ_HARD}")

    # ------------------------------
    # 1) Cargar dataset base V7
    # ------------------------------
    base = np.load(NPZ_BASE, allow_pickle=True)
    X_base = base["X"]
    y_base = base["y"]

    print(f"   Base -> X: {X_base.shape}, y: {y_base.shape}")
    print(f"      Clases base: {{0: {(y_base == 0).sum()}, 1: {(y_base == 1).sum()}}}")

    # ------------------------------
    # 2) Cargar hard negatives
    # ------------------------------
    hard = np.load(NPZ_HARD, allow_pickle=True)
    X_hard = hard["X"]
    y_hard = hard["y"]  # debería ser todo 0

    print(f"   Hard -> X: {X_hard.shape}, y: {y_hard.shape}")
    print(f"      Clases hard: {{0: {(y_hard == 0).sum()}, 1: {(y_hard == 1).sum()}}}")

    # ------------------------------
    # 3) Combinar datasets
    # ------------------------------
    X = np.concatenate([X_base, X_hard], axis=0)
    y = np.concatenate([y_base, y_hard], axis=0)

    print(f"🧱 Dataset combinado V7.1")
    print(f"   X_total: {X.shape}")
    print(f"   y_total: {y.shape}")
    print(f"   Clases totales: {{0: {(y == 0).sum()}, 1: {(y == 1).sum()}}}")

    # ------------------------------
    # 4) Split train/val
    # ------------------------------
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"   Train: X={X_train.shape}, y={y_train.shape}")
    print(f"   Val  : X={X_val.shape},  y={y_val.shape}")

    # ------------------------------
    # 5) Entrenar RF V7.1 (Turbo)
    # ------------------------------
    print("🚀 Entrenando RandomForest V7.1 (con hard negatives)...")

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,                 # TURBO: todos los cores
        random_state=42,
        class_weight="balanced_subsample",
        verbose=1,
    )

    rf.fit(X_train, y_train)

    # ------------------------------
    # 6) Evaluación rápida
    # ------------------------------
    print("📊 Evaluando en VALIDACIÓN...")

    y_val_pred = rf.predict(X_val)
    y_val_proba = rf.predict_proba(X_val)[:, 1]

    try:
        auc_val = roc_auc_score(y_val, y_val_proba)
    except Exception:
        auc_val = float("nan")

    print(f"   AUC val: {auc_val:.5f}")
    print("   Confusion matrix (val):")
    print(confusion_matrix(y_val, y_val_pred))
    print("   Classification report (val):")
    print(classification_report(y_val, y_val_pred, digits=4))

    # ------------------------------
    # 7) Guardar modelo
    # ------------------------------
    OUT_MODEL.parent.mkdir(exist_ok=True, parents=True)
    joblib.dump(rf, OUT_MODEL)
    print(f"✅ RF V7.1 (con hard negatives) guardado en: {OUT_MODEL}")


if __name__ == "__main__":
    main()