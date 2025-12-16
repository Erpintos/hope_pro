#!/usr/bin/env python3
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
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

OUT_RF_MODEL = ROOT / "pintos_shock_rf.joblib"
OUT_XGB_MODEL = ROOT / "pintos_shock_xgb.joblib"
OUT_HYB_MODEL = ROOT / "pintos_shock_hybrid.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_3MODELS.json"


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


def train_and_report(name, clf, X_train, y_train, X_test, y_test):
    print(f"\n🧠 Entrenando modelo {name}...")
    clf.fit(X_train, y_train)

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

    print(f"\n=== {name} REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 (thr=0.50): {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    return {
        "AUC": float(auc),
        "F1_at_0.5": float(f1_default),
        "best_threshold": float(best_thr),
        "best_F1": float(best_f1),
    }


def main():
    print("📂 Cargando ventanas SHOCK / NO_SHOCK (GLOBAL) para 3 modelos...")

    df_list = []

    # ---- Bases clásicas ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_mitbih.csv", "MITBIH"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_vfdb.csv", "VFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_cudb.csv", "CUDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_fantasia.csv", "FANTASIA"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_nsrdb.csv", "NSRDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_incart.csv", "INCART"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_edb.csv", "EDB"))

    # ---- Bases nuevas PhysioNet (si existen) ----
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_afdb.csv", "AFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ltafdb.csv", "LTAFDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbdb.csv", "PTBDB"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_ptbxl.csv", "PTBXL"))
    df_list.append(load_csv_if_exists(ROOT / "shock_windows_sddb.csv", "SDDB"))

    # ---- Hard negatives 200/207 ----
    df_list.append(
        load_csv_if_exists(ROOT / "shock_windows_hard_200_207.csv", "HARD_200_207")
    )

    # Filtrar Nones
    df_list = [df for df in df_list if df is not None]

    if not df_list:
        print("❌ No se han encontrado CSV de ventanas. Nada que entrenar.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ No existe la columna 'shock' en los CSV.")
        return

    print(f"\n📊 Total ventanas: {len(df)}")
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

    # Ratio de clases para XGBoost
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    pos_weight = float(n_neg) / max(n_pos, 1)

    # ---------------------------------------------------------
    # 1) RandomForest
    # ---------------------------------------------------------
    rf_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    rf_metrics = train_and_report(
        "PINTOS-SHOCK RF", rf_clf, X_train, y_train, X_test, y_test
    )

    # ---------------------------------------------------------
    # 2) XGBoost
    # ---------------------------------------------------------
    xgb_clf = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
        tree_method="hist",
    )

    xgb_metrics = train_and_report(
        "PINTOS-SHOCK XGB", xgb_clf, X_train, y_train, X_test, y_test
    )

    # ---------------------------------------------------------
    # 3) Híbrido RF + XGB (VotingClassifier)
    # ---------------------------------------------------------
    print("\n⚡ Entrenando modelo híbrido RF+XGB (soft voting)...")

    hybrid = VotingClassifier(
        estimators=[("rf", rf_clf), ("xgb", xgb_clf)],
        voting="soft",
        n_jobs=-1,
    )

    hyb_metrics = train_and_report(
        "PINTOS-SHOCK HYBRID", hybrid, X_train, y_train, X_test, y_test
    )

    # ---------------------------------------------------------
    # Guardar modelos
    # ---------------------------------------------------------
    joblib.dump(rf_clf, OUT_RF_MODEL)
    print(f"\n💾 RF guardado en {OUT_RF_MODEL}")

    joblib.dump(xgb_clf, OUT_XGB_MODEL)
    print(f"💾 XGB guardado en {OUT_XGB_MODEL}")

    joblib.dump(hybrid, OUT_HYB_MODEL)
    print(f"💾 Híbrido RF+XGB guardado en {OUT_HYB_MODEL}")

    # ---------------------------------------------------------
    # Guardar métricas resumen
    # ---------------------------------------------------------
    metrics = {
        "n_samples": int(len(df)),
        "class_counts": {
            "0": int((y == 0).sum()),
            "1": int((y == 1).sum()),
        },
        "features": feature_cols,
        "sources": sorted(df["source"].unique().tolist()),
        "rf": rf_metrics,
        "xgb": xgb_metrics,
        "hybrid": hyb_metrics,
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Métricas de los 3 modelos guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()