#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Meta / etiqueta
META_COLS = {"db", "record", "start_sec", "end_sec"}
LABEL_COL = "shock"


def main():
    parser = argparse.ArgumentParser(
        description="Entrena Random Forest V6 (multibase shock) desde CSV global."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="shock_windows_v6_global_FINAL.csv",
        help="CSV con features V6 (multi-base).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="train/models/pintos_shock_v6_multibase_rf.joblib",
        help="Ruta de salida para el modelo entrenado.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Porcentaje para validación (default 0.2).",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Límite opcional de filas para entrenar (debug). None = todas.",
    )
    parser.add_argument(
        "--n_estimators",
        type=int,
        default=500,
        help="Número de árboles del RF.",
    )
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Profundidad máxima del RF (None = sin límite).",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")

    print("📂 CSV:", csv_path)

    # --- Cargar CSV completo ---
    df = pd.read_csv(csv_path)
    n_total = len(df)
    print(f"🔢 Filas totales en CSV: {n_total}")

    if args.max_rows is not None and args.max_rows < n_total:
        # Submuestreo estratificado (por si quieres debug rápido)
        print(f"✂️ max_rows={args.max_rows} -> submuestreo estratificado...")
        df = df.groupby(LABEL_COL, group_keys=False).apply(
            lambda g: g.sample(
                frac=min(1.0, args.max_rows / n_total),
                random_state=27
            )
        )
        df = df.reset_index(drop=True)
        print(f"   Filas tras submuestreo: {len(df)}")

    # --- Features y labels ---
    if LABEL_COL not in df.columns:
        raise RuntimeError(f"El CSV no contiene la columna de etiqueta '{LABEL_COL}'.")

    # Filtramos etiquetas 0/1 por seguridad
    df = df[df[LABEL_COL].isin([0, 1])].reset_index(drop=True)
    print(f"✅ Filas tras filtrar etiqueta 0/1: {len(df)}")

    feature_cols = [
        c for c in df.columns
        if c not in META_COLS and c != LABEL_COL
    ]
    print(f"🧠 Nº de features: {len(feature_cols)}")
    print("   Features:", feature_cols)

    X = df[feature_cols].to_numpy(dtype=np.float32)   # (N, F)
    y = df[LABEL_COL].to_numpy(dtype=np.int8)         # (N,)

    # --- Train / Val split ---
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=27,
    )

    print(f"📊 Split:")
    print(f"   Train: {X_train.shape[0]} filas")
    print(f"   Val:   {X_val.shape[0]} filas")

    # --- Modelo RF ---
    print("\n🚀 Entrenando RandomForest V6...")
    rf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=27,
        max_features="sqrt",
    )

    rf.fit(X_train, y_train)
    print("✅ Entrenamiento completado.")

    # --- Evaluación ---
    print("\n📈 Evaluación en VALIDACIÓN:")
    y_pred = rf.predict(X_val)
    if hasattr(rf, "predict_proba"):
        y_proba = rf.predict_proba(X_val)[:, 1]
    else:
        y_proba = None

    # Matriz de confusión
    print("\n🧱 Matriz de confusión:")
    print(confusion_matrix(y_val, y_pred))

    # Reporte clásico
    print("\n📋 Classification report:")
    print(classification_report(y_val, y_pred, digits=4))

    # AUC-ROC
    if y_proba is not None:
        auc = roc_auc_score(y_val, y_proba)
        print(f"🏆 ROC-AUC: {auc:.4f}")

    # --- Importancias de features ---
    importances = rf.feature_importances_
    idx_sorted = np.argsort(importances)[::-1]

    print("\n🌲 TOP 15 features por importancia:")
    for i in idx_sorted[:15]:
        print(f"   {feature_cols[i]:<15s}  {importances[i]:.4f}")

    # --- Guardar modelo ---
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": rf,
        "feature_cols": feature_cols,
        "meta": {
            "csv": str(csv_path),
            "test_size": args.test_size,
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
        },
    }

    joblib.dump(bundle, out_path)
    print(f"\n💾 Modelo guardado en: {out_path}")


if __name__ == "__main__":
    main()