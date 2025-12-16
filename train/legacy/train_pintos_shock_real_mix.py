#!/usr/bin/env python3
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, roc_curve
)
import joblib

ROOT = Path(__file__).resolve().parent

OUT_MODEL = ROOT / "pintos_shock_real_mix.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_REAL_MIX.json"


def load_csv(path: Path, label: str):
    if not path.exists():
        print(f"⚠️ No existe {path}, ignorado.")
        return None
    df = pd.read_csv(path)
    df["source"] = label
    return df


def main():
    print("📂 Cargando ventanas SHOCK reales (VFDB + CUDB)...")

    df_vfdb = load_csv(ROOT / "shock_windows_vfdb.csv", "VFDB")
    df_cudb = load_csv(ROOT / "shock_windows_cudb.csv", "CUDB")

    if df_vfdb is None or df_cudb is None:
        print("❌ Faltan archivos VFDB o CUDB.")
        return

    df_shock = pd.concat([df_vfdb, df_cudb], ignore_index=True)
    df_shock["shock"] = 1
    print(f"   Ventanas SHOCK cargadas: {len(df_shock)}")

    print("\n📂 Cargando ventanas NO_SHOCK reales (FANTASIA + NSRDB + INCART)...")

    df_fant = load_csv(ROOT / "shock_windows_fantasia.csv", "FANTASIA")
    df_nsr  = load_csv(ROOT / "shock_windows_nsrdb.csv", "NSRDB")
    df_inc  = load_csv(ROOT / "shock_windows_incart.csv", "INCART")

    dfs_noshock = [d for d in [df_fant, df_nsr, df_inc] if d is not None]

    if not dfs_noshock:
        print("❌ No se encontraron bases NO_SHOCK.")
        return

    df_noshock = pd.concat(dfs_noshock, ignore_index=True)
    df_noshock["shock"] = 0

    print(f"   Ventanas NO_SHOCK cargadas: {len(df_noshock)}")

    # Total
    df = pd.concat([df_shock, df_noshock], ignore_index=True)
    print(f"\n📊 Total ventanas: {len(df)}")
    print(df["shock"].value_counts())

    # Features
    drop = {"db", "record", "start_sec", "end_sec", "shock", "source"}
    feature_cols = [c for c in df.columns if c not in drop]

    X = df[feature_cols].fillna(0.0).to_numpy(float)
    y = df["shock"].astype(int).to_numpy()

    # Split estratificado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n🧠 Entrenando RandomForest (SHOCK REAL MIX)...")

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced"
    )

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]

    # Buscar threshold óptimo
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1
    best_thr = 0.5
    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== SHOCK REAL MIX REPORT ===")
    print(f"AUC: {roc_auc_score(y_test, y_proba):.6f}")
    print(f"Best thr: {best_thr:.4f}")
    print(f"Best F1: {best_f1:.4f}\n")

    y_best = (y_proba >= best_thr).astype(int)

    print(classification_report(y_test, y_best, digits=4))
    print(confusion_matrix(y_test, y_best))

    clf.threshold_ = float(best_thr)

    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo guardado en {OUT_MODEL}")

    with open(OUT_METRICS, "w") as f:
        json.dump(
            {
                "best_thr": float(best_thr),
                "best_f1": float(best_f1),
                "features": feature_cols,
                "n_samples": int(len(df)),
            },
            f,
            indent=2,
        )

    print(f"💾 Métricas guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()