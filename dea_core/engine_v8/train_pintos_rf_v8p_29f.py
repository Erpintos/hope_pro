#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_pintos_rf_v8p_29f.py
--------------------------

Entrena el RandomForest V8P con 29 features (incluyendo df_hz_robusto).

- Lee uno o dos NPZ:
    • train_npz: obligatorio
    • val_npz:   opcional (si no se pasa, hace split interno 80/20)

- Asume que los NPZ tienen:
    • signals: (N, 29)  -> features
    • labels:  (N,)     -> 0/1

- Usa turbo automático: n_jobs = cpu_count() - 1

Salida:
    • Modelo RF guardado con joblib
    • Métricas básicas en consola
"""

from __future__ import annotations

import argparse
import multiprocessing
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------
# Utils
# ---------------------------------------------------------

def load_npz_dataset(npz_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    npz_path = Path(npz_path)
    if not npz_path.exists():
        raise FileNotFoundError(f"No se encuentra el NPZ: {npz_path}")

    data = np.load(npz_path, allow_pickle=True)

    if "signals" not in data or "labels" not in data:
        raise ValueError(f"{npz_path} debe contener 'signals' y 'labels'.")

    X = np.asarray(data["signals"], dtype=np.float32)
    y = np.asarray(data["labels"], dtype=np.int64)

    if X.ndim != 2:
        raise ValueError(f"'signals' debe ser (N, F). Recibido: {X.shape}")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError(
            f"'labels' debe ser (N,) con la misma N que signals. "
            f"signals: {X.shape}, labels: {y.shape}"
        )

    if X.shape[1] != 29:
        raise ValueError(
            f"Esperaba 29 features, pero 'signals' tiene {X.shape[1]}. "
            f"Asegúrate de usar el extractor V7/V8P con df_hz_robusto (29F)."
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("X contiene NaN/inf. Revisa el extractor de features.")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contiene valores no finitos.")

    return X, y


def build_rf_model(n_jobs: int) -> RandomForestClassifier:
    """
    RandomForest V8P-turbo:
      - many trees
      - robusto a ruido
      - class_weight balanceado
    """
    rf = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=42,
        oob_score=True,
    )
    return rf


def print_metrics(tag: str, y_true: np.ndarray, y_proba: np.ndarray) -> None:
    y_pred = (y_proba >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred)

    print(f"\n===== {tag} METRICS =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("Confusion matrix [rows=true, cols=pred]:")
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4))


# ---------------------------------------------------------
# Main training
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Entrena RandomForest V8P con 29 features (df_hz_robusto incluida)."
    )
    parser.add_argument(
        "--train_npz",
        type=str,
        required=True,
        help="Ruta al NPZ de entrenamiento (signals:(N,29), labels:(N,))",
    )
    parser.add_argument(
        "--val_npz",
        type=str,
        default=None,
        help="Ruta al NPZ de validación (opcional). Si no se pasa, se hace split 80/20 interno.",
    )
    parser.add_argument(
        "--out_model",
        type=str,
        default="rf_v8p_29f.joblib",
        help="Ruta de salida para el modelo RF entrenado.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Proporción de validación cuando no se pasa val_npz (default: 0.2).",
    )

    args = parser.parse_args()

    train_npz = Path(args.train_npz)
    val_npz = Path(args.val_npz) if args.val_npz is not None else None
    out_model = Path(args.out_model)

    # Turbo automático: CPU_count - 1
    cpu_total = multiprocessing.cpu_count()
    n_jobs = max(cpu_total - 1, 1)
    print(f"🧠 RF V8P 29F - Turbo activado: n_jobs = {n_jobs} (CPUs totales = {cpu_total})")

    # -----------------------------
    # 1) Cargar datasets
    # -----------------------------
    print(f"\n📂 Cargando TRAIN NPZ: {train_npz}")
    X_train_all, y_train_all = load_npz_dataset(train_npz)
    print(f"   → X_train_all: {X_train_all.shape}, y_train_all: {y_train_all.shape}")

    if val_npz is not None and val_npz.exists():
        print(f"\n📂 Cargando VAL NPZ: {val_npz}")
        X_val, y_val = load_npz_dataset(val_npz)
        print(f"   → X_val: {X_val.shape}, y_val: {y_val.shape}")

        X_train = X_train_all
        y_train = y_train_all
    else:
        print("\n📂 Sin VAL NPZ → usando split interno 80/20")
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_all,
            y_train_all,
            test_size=args.test_size,
            random_state=42,
            stratify=y_train_all,
        )
        print(f"   → X_train: {X_train.shape}, y_train: {y_train.shape}")
        print(f"   → X_val  : {X_val.shape}, y_val  : {y_val.shape}")

    # -----------------------------
    # 2) Construir modelo RF
    # -----------------------------
    rf = build_rf_model(n_jobs=n_jobs)
    print("\n🚀 Entrenando RandomForest V8P (29 features)...")
    rf.fit(X_train, y_train)
    print("✅ Entrenamiento completado.")

    # -----------------------------
    # 3) Métricas OOB (si disponibles)
    # -----------------------------
    if hasattr(rf, "oob_score_"):
        print(f"\n📊 OOB score RF: {rf.oob_score_:.4f}")

    # -----------------------------
    # 4) Métricas en TRAIN + VAL
    # -----------------------------
    print("\n📈 Evaluando en TRAIN...")
    train_proba = rf.predict_proba(X_train)[:, 1]
    print_metrics("TRAIN", y_train, train_proba)

    print("\n📈 Evaluando en VAL...")
    val_proba = rf.predict_proba(X_val)[:, 1]
    print_metrics("VAL", y_val, val_proba)

    # -----------------------------
    # 5) Importancias de features
    # -----------------------------
    if hasattr(rf, "feature_importances_"):
        print("\n🔍 Feature importances (top 10):")
        importances = rf.feature_importances_
        idx_sorted = np.argsort(importances)[::-1]

        # Si tienes lista de nombres en el NPZ, puedes leerla; si no, nombres genéricos
        feature_names = [f"f{i}" for i in range(importances.shape[0])]
        # Si quieres, puedes sobreescribirlo manualmente aquí con FEATURE_NAMES_V8P.

        for rank, idx in enumerate(idx_sorted[:10], start=1):
            print(
                f"  {rank:2d}. {feature_names[idx]:20s}  {importances[idx]:.4f}"
            )

    # -----------------------------
    # 6) Guardar modelo
    # -----------------------------
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, out_model)
    print(f"\n💾 Modelo RF guardado en: {out_model}")

    print("\n🎯 RF V8P 29F listo para integrarse en PintosBrainV8P.")


if __name__ == "__main__":
    main()