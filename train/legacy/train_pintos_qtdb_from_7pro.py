#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from joblib import dump

CSV_PATH = "pintos_qtdb_from_7pro.csv"
MODEL_PATH = "pintos_qtdb_from_7pro.joblib"
DEFAULT_THRESHOLD = 0.5


def main():
    print(f"📂 Cargando dataset desde {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)

    # Columnas que NO son features
    non_features = {
        "rec_id",
        "sample",
        "ref_sample",
        "y",
    }

    feature_cols = [c for c in df.columns if c not in non_features]

    X = df[feature_cols].values
    y = df["y"].values.astype(int)

    print(f"🧮 Nº muestras: {len(y)}  |  Positivos: {np.sum(y)}  |  Negativos: {np.sum(y == 0)}")
    print(f"🧾 Nº features: {len(feature_cols)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=27, stratify=y
    )

    print("\n🚂 Entrenando RandomForest (Pintos QTDB desde 7 PRO)...")
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        n_jobs=-1,
        class_weight="balanced",
        random_state=27,
    )
    clf.fit(X_train, y_train)

    # Evaluación
    print("\n📊 Evaluando en test (threshold fijo = 0.5)...")
    proba_test = clf.predict_proba(X_test)[:, 1]
    y_pred = (proba_test >= DEFAULT_THRESHOLD).astype(int)

    se = recall_score(y_test, y_pred) * 100.0
    pp = precision_score(y_test, y_pred, zero_division=0) * 100.0
    f1 = f1_score(y_test, y_pred) * 100.0

    print(f"  Sensibilidad (Se): {se:6.2f}%")
    print(f"  Precisión   (+P): {pp:6.2f}%")
    print(f"  F1 Score       : {f1:6.3f}%")

    # Guardar modelo y metadata básica
    payload = {
        "model": clf,
        "features": feature_cols,
        "threshold": DEFAULT_THRESHOLD,
        "metrics_test": {
            "Se": se,
            "+P": pp,
            "F1": f1,
        },
    }

    dump(payload, MODEL_PATH)
    print(f"\n💾 Modelo guardado en {MODEL_PATH}")
    print(f"   Threshold por defecto: {DEFAULT_THRESHOLD}")


if __name__ == "__main__":
    main()