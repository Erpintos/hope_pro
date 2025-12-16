#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrena RandomForest V7 sobre shock_features_v7_global_balanced.npz
Guarda: train/models/pintos_shock_v7_multibase_rf.joblib
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    npz_path = ROOT / "shock_features_v7_global_balanced.npz"
    print(f"📂 Cargando NPZ V7: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]
    y = data["y"]

    print("   X shape:", X.shape)
    print("   y shape:", y.shape)
    print("   Clases:", {int(v): int((y == v).sum()) for v in [0, 1]})

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=27, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        n_jobs=-1,
        random_state=27,
        class_weight="balanced_subsample",
    )

    print("🚀 Entrenando RF V7...")
    rf.fit(X_train, y_train)

    # Métricas
    p_val = rf.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, p_val)
    print(f"📈 AUC Val RF V7: {auc:.5f}")
    print(classification_report(y_val, p_val > 0.5, digits=3))

    out_path = ROOT / "train" / "models" / "pintos_shock_v7_multibase_rf.joblib"
    out_path.parent.mkdir(exist_ok=True)
    joblib.dump({"rf": rf}, out_path)
    print(f"✅ RF V7 guardado en: {out_path}")


if __name__ == "__main__":
    main()