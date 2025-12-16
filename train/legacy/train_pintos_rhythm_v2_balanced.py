#!/usr/bin/env python3
import json
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score, roc_curve, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

IN_CSV = "shock_windows_rhythm_v2.csv"
OUT_MODEL = "pintos_rhythm_v2_rf_balanced.joblib"
OUT_METRICS = "metrics_RHYTHM_V2_BALANCED.json"

def main():

    print("📂 Cargando CSV de ritmo...")
    df = pd.read_csv(IN_CSV, low_memory=False)

    if "shock" not in df.columns:
        raise ValueError("❌ No existe columna shock en el CSV.")

    df = df.rename(columns={"shock": "label"})

    print("📊 Balance original:")
    print(df["label"].value_counts())

    # -----------------------------
    # BALANCE REAL (undersampling)
    # -----------------------------
    df_major = df[df.label == 0]
    df_minor = df[df.label == 1]

    target_major = min(len(df_major), 80000)  # aprox ratio 1:5
    print(f"➡️ Downsampling de {len(df_major)} → {target_major}")

    df_major_ds = resample(
        df_major,
        replace=False,
        n_samples=target_major,
        random_state=42
    )

    df_bal = pd.concat([df_major_ds, df_minor]).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print("\n📊 Balance NUEVO (después de undersampling):")
    print(df_bal["label"].value_counts())

    drop_cols = {"db","record","start_sec","end_sec","label","source"}
    features = [c for c in df_bal.columns if c not in drop_cols]

    X = df_bal[features].to_numpy()
    y = df_bal["label"].to_numpy()

    print("\n🧱 Features usadas:")
    for c in features:
        print(" -", c)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )

    print("\n🧠 Entrenando RandomForest RITMO V2 BALANCED...")
    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    y_pred05 = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    f1_05 = f1_score(y_test, y_pred05)

    # threshold óptimo
    fpr, tpr, thr = roc_curve(y_test, y_proba)
    best_thr = 0.5
    best_f1 = -1

    for t in thr:
        yp = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, yp)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = t

    print("\n=== RHYTHM V2 BALANCED REPORT ===")
    print(f"AUC = {auc:.6f}")
    print(f"F1@0.50 = {f1_05:.6f}")
    print(f"Threshold óptimo = {best_thr:.4f}")
    print(f"F1 óptimo = {best_f1:.6f}")
    print()
    print(classification_report(y_test, (y_proba>=best_thr).astype(int)))
    print(confusion_matrix(y_test, (y_proba>=best_thr).astype(int)))

    import joblib
    joblib.dump(clf, OUT_MODEL)

    metrics = {
        "AUC": float(auc),
        "F1_at_0.5": float(f1_05),
        "best_threshold": float(best_thr),
        "best_F1": float(best_f1),
        "n_samples": int(len(df_bal)),
        "features": features,
        "class_counts": df_bal["label"].value_counts().to_dict(),
    }

    with open(OUT_METRICS, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n💾 Modelo guardado en {OUT_MODEL}")
    print(f"💾 Métricas guardadas en {OUT_METRICS}")

if __name__ == "__main__":
    main()