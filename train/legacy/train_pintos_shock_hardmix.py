# train_pintos_shock_hardmix.py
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
OUT_MODEL = ROOT / "pintos_shock_hardmix_rf.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_HARDMIX.json"


def load_csv_if_exists(path: Path, tag: str):
    if not path.exists():
        print(f"⚠️ No se encontró {path}, se ignora.")
        return None
    df = pd.read_csv(path)
    df["source"] = tag
    return df


def main():
    print("📂 Cargando ventanas shock/no-shock para HARD MIX...")

    df_list = []

    # POSITIVOS REALES (VF/VT)
    vfdb = load_csv_if_exists(ROOT / "shock_windows_vfdb.csv", "VFDB")
    if vfdb is not None:
        df_list.append(vfdb)

    cudb = load_csv_if_exists(ROOT / "shock_windows_cudb.csv", "CUDB")
    if cudb is not None:
        df_list.append(cudb)

    # NEGATIVOS REALES (no shock)
    fantasia = load_csv_if_exists(ROOT / "shock_windows_fantasia.csv", "FANTASIA")
    if fantasia is not None:
        df_list.append(fantasia)

    nsrdb = load_csv_if_exists(ROOT / "shock_windows_nsrdb.csv", "NSRDB")
    if nsrdb is not None:
        df_list.append(nsrdb)

    incart = load_csv_if_exists(ROOT / "shock_windows_incart.csv", "INCART")
    if incart is not None:
        df_list.append(incart)

    # NEGATIVOS DUROS (200, 207)
    mit_hard = load_csv_if_exists(ROOT / "shock_windows_mitbih_hard.csv", "MITBIH_HARD")
    if mit_hard is not None:
        df_list.append(mit_hard)

    if not df_list:
        print("❌ No se cargó ningún CSV. Revisa rutas.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ Falta columna 'shock' en los CSV.")
        return

    print("\n📊 Balance de clases (shock):")
    print(df["shock"].value_counts())

    # Selección de features: todo menos estas
    drop_cols = {"db", "record", "start_sec", "end_sec", "shock", "source"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n🧬 Features usadas:")
    print(feature_cols)

    X = df[feature_cols].fillna(0.0).to_numpy(dtype=float)
    y = df["shock"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-SHOCK (HARD MIX)...")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_default = f1_score(y_test, y_pred_05)

    # Threshold óptimo para F1
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_thr = 0.5
    best_f1 = -1.0
    for t in thr:
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, pred)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== PINTOS-SHOCK HARD MIX REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 @0.50: {f1_default:.4f}")
    print(f"Best Threshold (F1): {best_thr:.4f}")
    print(f"Best F1: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    # Guardar threshold óptimo dentro del modelo
    clf.threshold_ = float(best_thr)

    joblib.dump(clf, OUT_MODEL)
    print(f"\n💾 Modelo SHOCK HARD MIX guardado en: {OUT_MODEL}")

    metrics = {
        "AUC": float(auc),
        "F1_default_0.5": float(f1_default),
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

    print(f"💾 Métricas guardadas en: {OUT_METRICS}")


if __name__ == "__main__":
    main()