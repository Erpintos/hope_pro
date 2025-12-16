import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent
OUT_MODEL = ROOT / "pintos_shock_real_mix_rf.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_REAL_MIX.json"

def load_csv(path, name):
    if path.exists():
        print(f"→ {name}")
        df = pd.read_csv(path)
        df["source"] = name
        return df
    else:
        print(f"⚠️ Falta {name}")
        return None

def main():

    print("📂 Cargando ventanas reales (MIX) ...")

    # Positivos reales
    vfdb = load_csv(ROOT / "shock_windows_vfdb.csv", "VFDB")
    cudb = load_csv(ROOT / "shock_windows_cudb.csv", "CUDB")

    # Negativos reales
    nsr = load_csv(ROOT / "shock_windows_nsrdb.csv", "NSRDB")
    fns = load_csv(ROOT / "shock_windows_fantasia.csv", "FANTASIA")
    inc = load_csv(ROOT / "shock_windows_incart.csv", "INCART")
    mit = load_csv(ROOT / "shock_windows_mitbih.csv", "MITBIH")

    df_list = [d for d in [vfdb, cudb, nsr, fns, inc, mit] if d is not None]

    if not df_list:
        print("❌ No hay datos.")
        return

    df = pd.concat(df_list, ignore_index=True)

    print("\nBalance de clases:")
    print(df["shock"].value_counts())

    drop_cols = {"db", "record", "start_sec", "end_sec", "shock", "source"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].fillna(0.0).to_numpy(float)
    y = df["shock"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.20, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    print("\n🧠 Entrenando RandomForest SHOCK REAL MIX...")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]

    # Threshold óptimo
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_f1 = -1
    best_thr = 0.50

    for t in thr:
        f1 = f1_score(y_test, (y_proba >= t).astype(int))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    auc = roc_auc_score(y_test, y_proba)

    print("\n=== SHOCK REAL MIX REPORT ===")
    print(f"AUC: {auc:.6f}")
    print(f"Best thr: {best_thr:.4f}")
    print(f"Best F1:  {best_f1:.4f}\n")
    print(classification_report(y_test, (y_proba >= best_thr).astype(int)))
    print(confusion_matrix(y_test, (y_proba >= best_thr).astype(int)))

    clf.threshold_ = float(best_thr)
    joblib.dump(clf, OUT_MODEL)

    print(f"\n💾 Modelo guardado en {OUT_MODEL}")

    with open(OUT_METRICS, "w") as f:
        json.dump(
            {
                "AUC": float(auc),
                "best_threshold": float(best_thr),
                "best_F1": float(best_f1),
                "samples": len(df),
                "features": feature_cols,
            },
            f, indent=2
        )

    print(f"💾 Métricas guardadas en {OUT_METRICS}")

if __name__ == "__main__":
    main()