# train_pintos_shock_hardneg.py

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


HERE = Path(__file__).resolve().parent

# Detectar carpeta de datos: si aquí no hay CSV, miramos el padre
if (HERE / "shock_windows_vfdb.csv").exists():
    DATA_ROOT = HERE
else:
    DATA_ROOT = HERE.parent

OUT_MODEL = DATA_ROOT / "pintos_shock_hardneg_rf.joblib"
OUT_METRICS = DATA_ROOT / "metrics_SHOCK_HARDNEG.json"


def load_csv_if_exists(path: Path, source_name: str):
    if path.exists():
        df = pd.read_csv(path)
        df["source"] = source_name
        print(f"→ Cargado {path} ({len(df)} filas)")
        return df
    else:
        print(f"⚠️ No se encontró {path}, se ignora.")
        return None


def main():
    print("📂 Cargando ventanas SHOCK reales (VFDB + CUDB) y NO_SHOCK (Fantasia + NSRDB + INCART + HARD 200/207)...")

    df_list = []

    vfdb = load_csv_if_exists(DATA_ROOT / "shock_windows_vfdb.csv", "VFDB")
    cudb = load_csv_if_exists(DATA_ROOT / "shock_windows_cudb.csv", "CUDB")
    fantasia = load_csv_if_exists(DATA_ROOT / "shock_windows_fantasia.csv", "FANTASIA")
    nsrdb = load_csv_if_exists(DATA_ROOT / "shock_windows_nsrdb.csv", "NSRDB")
    incart = load_csv_if_exists(DATA_ROOT / "shock_windows_incart.csv", "INCART")
    hard = load_csv_if_exists(DATA_ROOT / "shock_windows_hard_200_207.csv", "HARD_NEG_200_207")

    for df in [vfdb, cudb, fantasia, nsrdb, incart, hard]:
        if df is not None:
            df_list.append(df)

    if not df_list:
        print("❌ No se han encontrado CSV de ventanas.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ No hay columna 'shock' en los CSV.")
        return

    print(f"\nTotal ventanas: {len(df)}")
    print("Balance de clases (0=NO_SHOCK, 1=SHOCK):")
    print(df["shock"].value_counts())

    drop_cols = {
        "db",
        "record",
        "start_sec",
        "end_sec",
        "shock",
        "source",
    }
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\nFeatures usadas:")
    print(feature_cols)

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-SHOCK (con hard negatives 200/207)...")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_05)

    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1.0
    best_thr = 0.5

    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(t)

    print("\n=== PINTOS-SHOCK HARD-NEG TRAINING REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1@0.50: {f1_default:.6f}")
    print(f"Threshold óptimo (F1): {best_thr:.4f}")
    print(f"F1 óptimo: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    clf.threshold_ = best_thr

    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo guardado en {OUT_MODEL}")

    metrics = {
        "AUC": float(auc),
        "F1_at_0.50": float(f1_default),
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

    print(f"💾 Métricas guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()