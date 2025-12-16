import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_fscore_support,
    roc_curve,
)
import joblib

CSV_PATH = "pintos_edb_from_7pro.csv"
MODEL_PATH = "pintos_edb_rf_from_7pro.joblib"


def main():
    print(f"📂 Cargando dataset desde {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)

    feature_cols = [
        "votes",
        "dist_to_true",
        "has_neurokit",
        "has_hamilton",
        "has_pantompkins",
        "has_christov",
        "has_elgendi",
        "has_engzee",
        "has_gqrs",
    ]

    X = df[feature_cols].values
    y = df["label"].values

    print(f"Total muestras: {len(y)}  (positivas={np.sum(y)}, negativas={len(y) - np.sum(y)})")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=27, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        random_state=27,
        class_weight="balanced",
    )

    print("🚀 Entrenando RandomForest (Pintos EDB desde 7 PRO)...")
    clf.fit(X_train, y_train)

    # Probabilidades y métrica ROC
    y_proba = clf.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"\nROC-AUC: {roc_auc:.4f}")

    # Buscar umbral óptimo (por F1)
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    best_thr = 0.5
    best_f1 = -1

    for thr in thresholds:
        y_pred_thr = (y_proba >= thr).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            y_test, y_pred_thr, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    print(f"🔧 Umbral óptimo (por F1): {best_thr:.3f}  → F1={best_f1:.4f}")

    # Informe con ese umbral
    y_pred = (y_proba >= best_thr).astype(int)
    print("\n=== Classification report (umbral óptimo) ===")
    print(classification_report(y_test, y_pred, digits=4))

    # Guardar modelo + umbral
    payload = {
        "model": clf,
        "threshold": best_thr,
        "features": feature_cols,
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"\n✅ Modelo guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()