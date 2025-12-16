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

OUT_MODEL = ROOT / "pintos_shock_global_rf.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_GLOBAL.json"


# ---------------------------------------------------------
# Utilidad: cargar CSV si existe
# ---------------------------------------------------------
def load_csv_if_exists(path: Path, source_name: str):
    if path.exists():
        print(f"→ {path.name}")
        df = pd.read_csv(path)
        df["source"] = source_name
        return df
    else:
        print(f"⚠️ No se encontró {path.name}, se ignora.")
        return None


def main():
    print("📂 Cargando ventanas SHOCK / NO_SHOCK (GLOBAL)...")

    df_list = []

    # ---- MITBIH + derivados clásicos ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_mitbih.csv", "MITBIH"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_vfdb.csv", "VFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_cudb.csv", "CUDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_fantasia.csv", "FANTASIA"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_nsrdb.csv", "NSRDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_incart.csv", "INCART"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_edb.csv", "EDB"))

    # ---- Bases nuevas de PhysioNet (si ya has generado sus CSV) ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_afdb.csv", "AFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ltafdb.csv", "LTAFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbdb.csv", "PTBDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbxl.csv", "PTBXL"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_sddb.csv", "SDDB"))

    # ---- Hard negatives: 200 & 207 etiquetados como NO_SHOCK ----
    df_list.append(
        load_csv_if_exists(ROOT / "shock_windows_hard_200_207.csv", "HARD_200_207")
    )

    # Filtrar los None
    df_list = [df for df in df_list if df is not None]

    if not df_list:
        print("❌ No se han encontrado CSV de ventanas. Nada que entrenar.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ No existe la columna 'shock' en los CSV.")
        return

    print(f"\n📊 Total ventanas (antes de balancear): {len(df)}")
    print("Balance de clases (shock=1 / no-shock=0):")
    print(df["shock"].value_counts())

    # ---------------------------------------------------------
    # Balanceo de clases: limitar NO_SHOCK a un ratio razonable
    # ---------------------------------------------------------
    df_pos = df[df["shock"] == 1]
    df_neg = df[df["shock"] == 0]

    n_pos = len(df_pos)
    n_neg = len(df_neg)

    # Ratio NO_SHOCK : SHOCK (ajustable)
    RATIO = 20
    max_neg = RATIO * n_pos

    print(f"\n🎯 Objetivo de balanceo: mantener {n_pos} SHOCK y hasta {max_neg} NO_SHOCK (ratio {RATIO}:1)")

    if n_neg > max_neg:
        df_neg_sampled = df_neg.sample(n=max_neg, random_state=42)
    else:
        df_neg_sampled = df_neg

    df_balanced = pd.concat([df_pos, df_neg_sampled], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1.0, random_state=42)  # barajar

    df = df_balanced

    print("\n📊 Después de balancear:")
    print(df["shock"].value_counts())
    print(f"Total ventanas tras balanceo: {len(df)}")

    # ---------------------------------------------------------
    # Selección de features numéricos
    # ---------------------------------------------------------
    drop_cols = {
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
        "source",
    }

    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n🧱 Features usadas:")
    for c in feature_cols:
        print(f"   - {c}")

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    # ---------------------------------------------------------
    # Train / Test split
    # ---------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # ---------------------------------------------------------
    # Modelo: RandomForest para SHOCK GLOBAL
    # ---------------------------------------------------------
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-SHOCK GLOBAL...")
    clf.fit(X_train, y_train)

    # ---------------------------------------------------------
    # Evaluación
    # ---------------------------------------------------------
    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_05)

    # Buscar threshold óptimo para F1
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1.0
    best_thr = 0.5

    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== PINTOS-SHOCK GLOBAL TRAINING REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 (thr=0.50): {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    # Guardar threshold dentro del modelo
    clf.threshold_ = float(best_thr)

    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo global guardado en {OUT_MODEL}")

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
        "sources": sorted(df["source"].unique().tolist()),
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"💾 Métricas globales guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()