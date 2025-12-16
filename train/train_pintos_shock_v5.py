#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TRAIN_PINTOS_SHOCK_V5
---------------------
Entrena un RandomForest SHOCK V5 sobre features ya calculadas (V5).

Entrada:
  - NPZ con:
      X: matriz (N, n_features)
      y: vector (N,) con 0=no-shock, 1=shock

Salida:
  - Modelo .joblib
  - (Opcional) JSON con métricas.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
import joblib


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_npz", type=str, required=True)
    parser.add_argument("--fs", type=float, required=True)  # reservado por si lo necesitas
    parser.add_argument("--out_model", type=str, required=True)
    parser.add_argument("--out_metrics", type=str, default=None)

    args = parser.parse_args()

    in_path = Path(args.input_npz)
    if not in_path.exists():
        raise FileNotFoundError(f"NPZ no encontrado: {in_path}")

    print(f"📥 Cargando NPZ de features: {in_path}")
    data = np.load(in_path)
    if "X" not in data or "y" not in data:
        raise KeyError(f"{in_path} debe contener arrays 'X' y 'y'.")

    X = data["X"]
    y = data["y"].astype(int)

    print(f"   X.shape = {X.shape}, y.shape = {y.shape}")
    print(f"   Shock={np.sum(y==1)}, No-Shock={np.sum(y==0)}")

    # Split simple para evaluación rápida
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("🌲 Entrenando RandomForest V5 (class_weight='balanced')...")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_train, y_train)

    # Evaluación
    y_pred = clf.predict(X_val)
    y_proba = clf.predict_proba(X_val)[:, 1]

    report = classification_report(y_val, y_pred, output_dict=True)
    auc = roc_auc_score(y_val, y_proba)

    print("==============================================")
    print("   MÉTRICAS VALIDACIÓN (V5)")
    print("==============================================")
    print(classification_report(y_val, y_pred, digits=3))
    print(f"ROC-AUC: {auc:.3f}")

    # Guardar modelo
    out_model = Path(args.out_model)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out_model)
    print(f"💾 Modelo guardado en: {out_model}")

    # Guardar métricas
    if args.out_metrics:
        metrics = {
            "report": report,
            "roc_auc": float(auc),
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
        }
        mpath = Path(args.out_metrics)
        with open(mpath, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"💾 Métricas guardadas en: {mpath}")


if __name__ == "__main__":
    main()