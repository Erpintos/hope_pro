#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Entrenamiento del modelo SHOCK V6 con features fisiológicos (extractor_features_v6).

Objetivo:
    - Reusar tus ventanas etiquetadas (las mismas que usaste en V5),
      cargadas desde un NPZ:
          train/data/shock_windows_v5.npz

Contenido esperado del NPZ:
    - windows: np.ndarray shape (N, L)  -> ventanas de ECG
    - fs:      float o np.ndarray (N,)  -> frecuencia de muestreo en Hz
    - labels:  np.ndarray shape (N,)    -> 0 = NO_SHOCK, 1 = SHOCK

Salida:
    - train/models/pintos_shock_v6_physio.joblib
"""

from __future__ import annotations

import os
import sys
from typing import Iterator, Tuple

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------
#  RUTAS Y IMPORTS
# ---------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Extractor fisiológico V6
from train.extractor_features_v6 import compute_features_v6, FEATURE_NAMES_V6  # type: ignore


# ============================================================
# 1. GENERADOR DE VENTANAS ETIQUETADAS (DESDE NPZ)
# ============================================================

def iterate_labeled_windows() -> Iterator[Tuple[np.ndarray, float, int]]:
    """
    Lee un NPZ con:
        windows: (N, L)
        fs:      escalar o (N,)
        labels:  (N,)

    y genera:
        yield ventana_1D, fs, label
    """
    data_path = os.path.join(PROJECT_ROOT, "train", "data", "shock_windows_v5.npz")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"No encuentro el dataset de ventanas etiquetadas: {data_path}\n"
            f"Crea ese NPZ con 'windows', 'fs' y 'labels' a partir de tu pipeline V5."
        )

    npz = np.load(data_path, allow_pickle=True)
    windows = npz["windows"]          # (N, L)
    labels = npz["labels"]            # (N,)
    fs_arr = npz["fs"]                # escalar o (N,)

    # Normalizar fs_arr a array
    if np.isscalar(fs_arr):
        fs_arr = np.full((windows.shape[0],), float(fs_arr), dtype=float)
    else:
        fs_arr = np.asarray(fs_arr, dtype=float)

    N = windows.shape[0]
    if labels.shape[0] != N or fs_arr.shape[0] != N:
        raise ValueError(
            f"Dimensiones incompatibles en NPZ: "
            f"windows={windows.shape[0]}, labels={labels.shape[0]}, fs={fs_arr.shape[0]}"
        )

    for i in range(N):
        yield windows[i], float(fs_arr[i]), int(labels[i])


# ============================================================
# 2. CONSTRUCCIÓN DEL DATASET X, y CON FEATURES V6
# ============================================================

def build_dataset_from_windows() -> Tuple[np.ndarray, np.ndarray]:
    """
    Recorre todas las ventanas etiquetadas y aplica compute_features_v6.
    Devuelve:
        X: shape (N_samples, n_features)
        y: shape (N_samples,)
    """
    X_list = []
    y_list = []

    num_samples = 0
    num_pos = 0
    num_neg = 0

    print("🧪 Construyendo dataset con features V6...")
    for i, (window, fs, label) in enumerate(iterate_labeled_windows()):
        window = np.asarray(window, dtype=float).ravel()

        feats, _ = compute_features_v6(window, fs)  # shape (10,)
        X_list.append(feats)
        y_list.append(int(label))

        num_samples += 1
        if label == 1:
            num_pos += 1
        else:
            num_neg += 1

        if (i + 1) % 1000 == 0:
            print(f"  -> {i+1} ventanas procesadas...")

    if num_samples == 0:
        raise RuntimeError("No se han generado ventanas (N=0).")

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=int)

    print("")
    print(f"✅ Dataset construido:")
    print(f"   - N muestras: {num_samples}")
    print(f"   - Positivas (SHOCK): {num_pos}")
    print(f"   - Negativas (NO_SHOCK): {num_neg}")
    print(f"   - Dimensionalidad: {X.shape[1]} features (esperado: {len(FEATURE_NAMES_V6)})")
    print("")

    return X, y


# ============================================================
# 3. ENTRENAMIENTO DEL RANDOM FOREST FISIOLÓGICO V6
# ============================================================

def train_shock_model_v6(X: np.ndarray, y: np.ndarray):
    """
    Entrena un RandomForest balanceado con features fisiológicos V6.
    """
    print("📊 Dividiendo en train/valid...")
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("🌲 Entrenando RandomForest V6 (physio)...")
    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )

    clf.fit(X_train, y_train)

    print("✅ Modelo entrenado. Evaluando en valid...")
    y_proba = clf.predict_proba(X_valid)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    try:
        auc = roc_auc_score(y_valid, y_proba)
    except ValueError:
        auc = float("nan")

    print("")
    print("=== METRICAS VALIDACION (V6 PHYSIO) ===")
    print(f"ROC-AUC: {auc:.4f}")
    print("")
    print("MATRIZ DE CONFUSION:")
    print(confusion_matrix(y_valid, y_pred))
    print("")
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_valid, y_pred, digits=4))

    return clf


# ============================================================
# 4. GUARDADO DEL MODELO Y METADATOS
# ============================================================

def save_model_and_metadata(model, feature_names, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(out_dir, "pintos_shock_v6_physio.joblib")
    feat_path = os.path.join(out_dir, "pintos_shock_v6_physio_features.npy")

    dump(model, model_path)
    np.save(feat_path, np.array(feature_names))

    print("")
    print("💾 Modelo y metadatos guardados:")
    print(f"   - Modelo: {model_path}")
    print(f"   - Nombres de features: {feat_path}")


# ============================================================
# 5. MAIN
# ============================================================

def main():
    print("===============================================")
    print("  ENTRENAMIENTO SHOCK MODEL V6 (PHYSIO-FEATURES)")
    print("===============================================")
    print("")

    X, y = build_dataset_from_windows()
    clf = train_shock_model_v6(X, y)

    models_dir = os.path.join(PROJECT_ROOT, "train", "models")
    save_model_and_metadata(clf, FEATURE_NAMES_V6, models_dir)

    print("")
    print("✅ Entrenamiento V6 completado.")


if __name__ == "__main__":
    main()