#!/usr/bin/env python3
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent

OUT_MODEL = ROOT / "pintos_shock_global_xgb.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_GLOBAL_XGB.json"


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
    print("📂 Cargando ventanas SHOCK / NO_SHOCK (GLOBAL, XGB)...")

    df_list = []

    # ---- Bases clásicas ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_mitbih.csv", "MITBIH"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_vfdb.csv", "VFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_cudb.csv", "CUDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_fantasia.csv", "FANTASIA"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_nsrdb.csv", "NSRDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_incart.csv", "INCART"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_edb.csv", "EDB"))

    # ---- Bases nuevas ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_afdb.csv", "AFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ltafdb.csv", "LTAFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbdb.csv", "PTBDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbxl.csv", "PTBXL"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_sddb.csv", "SDDB"))

    # ---- Hard negatives (200 & 207) ----
    df_list.append(
        load_csv_if_exists(ROOT / "shock_windows_hard_200_207.csv", "HARD_200_207")
    )

    # Filtrar None
    df_list = [df for df in df_list if df is not None]

    if not df_list:
        print("❌ No se han encontrado CSV de ventanas. Nada que entrenar.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ No existe la columna 'shock' en los CSV.")
        return

    print(f"\n📊 Total ventanas (antes de subsampling): {len(df)}")
    print("Balance de clases (shock=1 / no-shock=0):")
    print(df["shock"].value_counts())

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

    # ---------------------------------------------------------
    # Subsampling de NO_SHOCK para XGB (ratio ~ 1:15)
    # ---------------------------------------------------------
    df_pos = df[df["shock"] == 1].copy()
    df_neg = df[df["shock"] == 0].copy()

    n_pos = len(df_pos)
    n_neg = len(df_neg)

    target_ratio = 15  # NO_SHOCK : SHOCK
    target_neg = min(n_neg, target_ratio * n_pos)

    print(f"\n🎯 Subsampling NO_SHOCK para XGB:")
    print(f"   Positivos (shock=1): {n_pos}")
    print(f"   Negativos totales (shock=0): {n_neg}")
    print(f"   Negativos usados (shock=0): {target_neg} (ratio ~ 1:{target_ratio})")

    df_neg_sampled = df_neg.sample(n=target_neg, random_state=42)

    df_bal = pd.concat([df_pos, df_neg_sampled], ignore_index=True)
    df_bal = df_bal.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"\n📊 Total ventanas tras subsampling: {len(df_bal)}")
    print("Nuevo balance de clases:")
    print(df_bal["shock"].value_counts())

    X = df_bal[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df_bal["shock"].astype(int).to_numpy()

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
    # Modelo: XGBoost para SHOCK GLOBAL
    # ---------------------------------------------------------
    n_pos_train = int((y_train == 1).sum())
    n_neg_train = int((y_train == 0).sum())
    scale_pos_weight = n_neg_train / max(n_pos_train, 1)

    print(f"\n⚖️ scale_pos_weight (neg/pos en train): {scale_pos_weight:.3f}")

    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )

    print("\n🧠 Entrenando XGBoost PINTOS-SHOCK GLOBAL...")
    xgb.fit(X_train, y_train)

    # ---------------------------------------------------------
    # Evaluación
    # ---------------------------------------------------------
    y_proba = xgb.predict_proba(X_test)[:, 1]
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

    print("\n=== PINTOS-SHOCK GLOBAL XGB REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 (thr=0.50): {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    # Guardar threshold dentro del modelo
    xgb.threshold_ = float(best_thr)

    joblib.dump(xgb, OUT_MODEL)
    print(f"\n💾 Modelo XGB global guardado en {OUT_MODEL}")

    metrics = {
        "AUC": float(auc),
        "F1_at_0.5": float(f1_default),
        "best_threshold": float(best_thr),
        "best_F1": float(best_f1),
        "n_samples_full": int(len(df)),
        "n_samples_balanced": int(len(df_bal)),
        "class_counts_full": {
            "0": int((df['shock'] == 0).sum()),
            "1": int((df['shock'] == 1).sum()),
        },
        "class_counts_balanced": {
            "0": int((df_bal['shock'] == 0).sum()),
            "1": int((df_bal['shock'] == 1).sum()),
        },
        "features": feature_cols,
        "sources": sorted(df["source"].unique().tolist()),
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"💾 Métricas XGB globales guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()