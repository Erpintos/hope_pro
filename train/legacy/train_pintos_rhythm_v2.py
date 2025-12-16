#!/usr/bin/env python3
"""
Entrenamiento del modelo de RITMO (RHYTHM V2) usando shock_windows_rhythm_v2.csv

Objetivo:
- Aprender a distinguir patrones de ritmo (regular vs caótico, etc.)
  usando las features avanzadas de ritmo que generamos en build_rhythm_windows_v2.py.

Salida:
- Modelo:  pintos_rhythm_v2_rf.joblib
- Métricas: metrics_RHYTHM_V2.json
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
IN_CSV = ROOT / "shock_windows_rhythm_v2.csv"

OUT_MODEL = ROOT / "pintos_rhythm_v2_rf.joblib"
OUT_METRICS = ROOT / "metrics_RHYTHM_V2.json"


def main():
    print("📂 Cargando ventanas de ritmo desde shock_windows_rhythm_v2.csv ...")

    if not IN_CSV.exists():
        print(f"❌ No se encontró {IN_CSV}. Ejecuta antes build_rhythm_windows_v2.py")
        return

    df = pd.read_csv(IN_CSV)

    if "shock" not in df.columns:
        print("❌ No existe columna 'shock' en shock_windows_rhythm_v2.csv")
        return

    print(f"📊 Total ventanas ritmo: {len(df)}")
    print("Balance de clases (shock=1 / no-shock=0):")
    print(df["shock"].value_counts())

    # ---------------------------------------------
    # Selección de features
    # ---------------------------------------------
    # Columnas de metadatos que NO son features
    drop_cols = {
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
    }

    # Nos quedamos con todo lo que no esté en drop_cols
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n🧱 Features de ritmo usadas:")
    for c in feature_cols:
        print(f"   - {c}")

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    # ---------------------------------------------
    # Train / Test split
    # ---------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # ---------------------------------------------
    # Modelo: RandomForest para RITMO
    # ---------------------------------------------
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-RHYTHM V2...")
    clf.fit(X_train, y_train)

    # ---------------------------------------------
    # Evaluación
    # ---------------------------------------------
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_05)

    # Threshold óptimo para F1
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1.0
    best_thr = 0.5

    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== PINTOS-RHYTHM V2 TRAINING REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 (thr=0.50): {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    # Guardamos threshold dentro del modelo
    clf.threshold_ = float(best_thr)

    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo de ritmo guardado en {OUT_MODEL}")

    metrics = {
        "AUC": float(auc),
        "F1_at_0.5": float(f1_default),
        "best_threshold": float(best_thr),
        "best_F1": float(best_f1),
        "n_samples": int(len(df)),
        "class_counts": {
            "0": int((y == 0).sum()),
            "1": int((y == 1).sum()),
        },
        "features": feature_cols,
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"💾 Métricas de ritmo guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()