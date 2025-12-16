#!/usr/bin/env python3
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
OUT_MODEL = ROOT / "pintos_shock_rhythm_v2_rf.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_RHYTHM_V2_RF.json"


def main():
    if not IN_CSV.exists():
        print(f"❌ No existe {IN_CSV}, ejecuta antes build_rhythm_windows_v2.py")
        return

    print(f"📂 Cargando ventanas Rhythm v2 desde {IN_CSV} ...")
    df = pd.read_csv(IN_CSV)

    if "shock" not in df.columns:
        print("❌ No existe la columna 'shock' en el CSV.")
        return

    print(f"\n📊 Total ventanas: {len(df)}")
    print("Balance de clases (shock=1 / no-shock=0):")
    print(df["shock"].value_counts())

    # columnas que NO son features
    drop_cols = {
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
    }

    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n🧱 Features usadas (Rhythm v2):")
    for c in feature_cols:
        print(f"   - {c}")

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-SHOCK Rhythm v2...")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_05)

    # threshold óptimo para F1
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1.0
    best_thr = 0.5

    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== PINTOS-SHOCK RHYTHM v2 RF REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 (thr=0.50): {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    clf.threshold_ = float(best_thr)
    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo Rhythm v2 RF guardado en {OUT_MODEL}")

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

    print(f"💾 Métricas Rhythm v2 RF guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()