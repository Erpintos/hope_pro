# train_pintos_shock_real_mix_hard.py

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

OUT_MODEL = ROOT / "pintos_shock_real_mix_hard.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_REAL_MIX_HARD.json"


def load_csv_if_exists(path: Path, source_name: str, force_shock: int | None = None):
    if not path.exists():
        print(f"⚠️ No se encontró {path.name}, se ignora.")
        return None

    df = pd.read_csv(path)
    df["source"] = source_name

    if force_shock is not None:
        df["shock"] = int(force_shock)

    if "shock" not in df.columns:
        raise ValueError(f"El fichero {path} no tiene columna 'shock' y no se ha forzado etiqueta.")

    return df


def main():
    print("📂 Cargando ventanas SHOCK reales (VFDB + CUDB) y NO_SHOCK (Fantasia + NSRDB + INCART + HARD 200/207)...")

    df_list = []

    # SHOCK reales (1)
    vfdb = load_csv_if_exists(ROOT / "shock_windows_vfdb.csv", "VFDB", force_shock=1)
    if vfdb is not None:
        df_list.append(vfdb)
        print(f"   → shock_windows_vfdb.csv: {len(vfdb)} filas")

    cudb = load_csv_if_exists(ROOT / "shock_windows_cudb.csv", "CUDB", force_shock=1)
    if cudb is not None:
        df_list.append(cudb)
        print(f"   → shock_windows_cudb.csv: {len(cudb)} filas")

    # NO_SHOCK reales (0)
    fantasia = load_csv_if_exists(
        ROOT / "shock_windows_fantasia.csv", "FANTASIA", force_shock=0
    )
    if fantasia is not None:
        df_list.append(fantasia)
        print(f"   → shock_windows_fantasia.csv: {len(fantasia)} filas")

    nsrdb = load_csv_if_exists(ROOT / "shock_windows_nsrdb.csv", "NSRDB", force_shock=0)
    if nsrdb is not None:
        df_list.append(nsrdb)
        print(f"   → shock_windows_nsrdb.csv: {len(nsrdb)} filas")

    incart = load_csv_if_exists(ROOT / "shock_windows_incart.csv", "INCART", force_shock=0)
    if incart is not None:
        df_list.append(incart)
        print(f"   → shock_windows_incart.csv: {len(incart)} filas")

    # HARD NEGATIVES (200 + 207) como NO_SHOCK
    hard = load_csv_if_exists(
        ROOT / "shock_windows_hard_200_207.csv", "MITBIH_HARD", force_shock=0
    )
    if hard is not None:
        df_list.append(hard)
        print(f"   → shock_windows_hard_200_207.csv: {len(hard)} filas")

    if not df_list:
        print("❌ No se han encontrado CSV de ventanas.")
        return

    df = pd.concat(df_list, ignore_index=True)

    if "shock" not in df.columns:
        print("❌ No hay columna 'shock' en el dataset combinado.")
        return

    print("\n📊 Resumen clases (0=NO_SHOCK, 1=SHOCK):")
    print(df["shock"].value_counts())

    # Seleccionar features (excluimos metadatos)
    drop_cols = {"db", "record", "start_sec", "end_sec", "shock", "source"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("\n🔧 Features usadas:")
    for c in feature_cols:
        print(f"   - {c}")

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
        class_weight="balanced",
    )

    print("\n🧠 Entrenando RandomForest PINTOS-SHOCK (REAL MIX + HARD 200/207)...")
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

    print("\n=== SHOCK REAL MIX + HARD (TRAINING REPORT) ===")
    print(f"AUC: {auc:.6f}")
    print(f"F1 @ 0.50: {f1_default:.6f}")
    print(f"Best threshold (F1): {best_thr:.4f}")
    print(f"Best F1: {best_f1:.6f}\n")

    y_best = (y_proba >= best_thr).astype(int)
    print(classification_report(y_test, y_best, digits=4))
    print("Matriz de confusión:")
    print(confusion_matrix(y_test, y_best))

    # Guardar threshold dentro del modelo
    clf.threshold_ = float(best_thr)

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
        "sources": df["source"].value_counts().to_dict(),
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"💾 Métricas guardadas en {OUT_METRICS}")


if __name__ == "__main__":
    main()