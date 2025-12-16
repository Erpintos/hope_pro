#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
Entrenamiento SHOCK V6 usando las bases WFDB directamente
y las features fisiológicas V6 (compute_features_v6).

Salida:
  - train/models/pintos_shock_v6_physio.joblib
  - train/models/pintos_shock_v6_physio_features.npy
"""

import os
import sys
from typing import List, Tuple

import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import wfdb

# Ruta raíz del proyecto (hope_pro)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Importa tu extractor fisiológico V6
from train.extractor_features_v6 import compute_features_v6, FEATURE_NAMES_V6  # type: ignore


# ---------------------------------------------------------
# CONFIGURACIÓN DE BASES (simple y clara)
# ---------------------------------------------------------

DB_CONFIGS = [
    # FASE NO-SHOCK (Sanos / arritmias no desfibrilables)
    {"name": "NSRDB", "path": os.path.join(PROJECT_ROOT, "nsrdb"), "label": 0},
    {"name": "FANTASIA", "path": os.path.join(PROJECT_ROOT, "fantasia"), "label": 0},
    {"name": "EDB", "path": os.path.join(PROJECT_ROOT, "edb"), "label": 0},
    # Si quieres usar MITBIH como NO_SHOCK global, descomenta:
    # {"name": "MITBIH", "path": os.path.join(PROJECT_ROOT, "mitbih"), "label": 0},

    # FASE SHOCK (FV / TV malignas)
    {"name": "VFDB", "path": os.path.join(PROJECT_ROOT, "vfdb"), "label": 1},
    {"name": "CUDB", "path": os.path.join(PROJECT_ROOT, "cudb"), "label": 1},
]


WIN_SEC = 4.0    # duración de ventana
STEP_SEC = 0.5   # paso entre ventanas


# ---------------------------------------------------------
# UTILIDADES WFDB
# ---------------------------------------------------------

def list_records(db_path: str) -> List[str]:
    """Lista nombres de registros WFDB en una carpeta (sin extensión)."""
    if not os.path.isdir(db_path):
        print(f"⚠️  DB no encontrada: {db_path} (se omite)")
        return []

    files = os.listdir(db_path)
    recs = set()
    for f in files:
        if f.endswith(".dat") or f.endswith(".hea"):
            recs.add(os.path.splitext(f)[0])
    rec_list = sorted(recs)
    print(f"📂 Base en {db_path}, registros encontrados: {len(rec_list)}")
    return rec_list


def load_ecg_record(db_path: str, record: str) -> Tuple[np.ndarray, float, int]:
    """Carga primer canal de un registro WFDB."""
    rec_path = os.path.join(db_path, record)
    rec = wfdb.rdrecord(rec_path)
    fs = float(rec.fs)
    sig = rec.p_signal[:, 0].astype(np.float32)
    return sig, fs, len(sig)


def build_windows(signal: np.ndarray, fs: float, win_sec: float, step_sec: float):
    """Genera ventanas deslizantes (t_centro, ventana)."""
    win_samples = int(round(win_sec * fs))
    step_samples = int(round(step_sec * fs))
    N = len(signal)

    start = 0
    while start + win_samples <= N:
        end = start + win_samples
        window = signal[start:end]
        center_sample = start + win_samples / 2.0
        t_sec = center_sample / fs
        yield t_sec, window
        start += step_samples


# ---------------------------------------------------------
# CONSTRUCCIÓN DEL DATASET (X, y)
# ---------------------------------------------------------

def build_dataset_from_wfdb() -> Tuple[np.ndarray, np.ndarray]:
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    total_windows = 0

    print("🧪 Construyendo dataset V6 desde bases WFDB...")
    print(f"   Ventana: {WIN_SEC:.1f}s  |  Paso: {STEP_SEC:.2f}s\n")

    for db_cfg in DB_CONFIGS:
        name = db_cfg["name"]
        path = db_cfg["path"]
        label = int(db_cfg["label"])

        print(f"=== Procesando base: {name}  (label={label}) ===")
        records = list_records(path)
        if not records:
            continue

        for rec in records:
            try:
                sig, fs, N = load_ecg_record(path, rec)
            except Exception as e:
                print(f"   ⚠️ Error cargando {name}/{rec}: {e} (se omite)")
                continue

            win_count = 0
            for _, window in build_windows(sig, fs, WIN_SEC, STEP_SEC):
                feats, _ = compute_features_v6(window, fs)  # (10,)
                X_list.append(feats)
                y_list.append(label)
                win_count += 1

            total_windows += win_count
            print(f"   -> {name}/{rec}: ventanas={win_count}, N={N}, fs={fs:.1f}")

        print("")

    if total_windows == 0:
        raise RuntimeError("No se ha generado ninguna ventana. Revisa rutas de bases.")

    X = np.vstack(X_list)               # (N_samples, n_features)
    y = np.array(y_list, dtype=int)     # (N_samples,)

    print("✅ Dataset V6 construido:")
    print(f"   - N ventanas: {X.shape[0]}")
    print(f"   - n_features: {X.shape[1]} (esperado: {len(FEATURE_NAMES_V6)})")
    print(f"   - Positivas (label=1): {int((y == 1).sum())}")
    print(f"   - Negativas (label=0): {int((y == 0).sum())}")
    print("")
    return X, y


# ---------------------------------------------------------
# ENTRENAMIENTO RF V6
# ---------------------------------------------------------

def train_shock_model_v6(X: np.ndarray, y: np.ndarray):
    print("📊 Train/valid split...")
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

    print("✅ Modelo entrenado. Evaluando en valid...\n")
    y_proba = clf.predict_proba(X_valid)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    try:
        auc = roc_auc_score(y_valid, y_proba)
    except ValueError:
        auc = float("nan")

    print("=== MÉTRICAS VALIDACIÓN V6 (PHYSIO) ===")
    print(f"ROC-AUC: {auc:.4f}\n")
    print("MATRIZ DE CONFUSIÓN:")
    print(confusion_matrix(y_valid, y_pred))
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_valid, y_pred, digits=4))

    return clf


# ---------------------------------------------------------
# GUARDADO
# ---------------------------------------------------------

def save_model_and_metadata(model, feature_names):
    models_dir = os.path.join(PROJECT_ROOT, "train", "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "pintos_shock_v6_physio.joblib")
    feat_path = os.path.join(models_dir, "pintos_shock_v6_physio_features.npy")

    dump(model, model_path)
    np.save(feat_path, np.array(feature_names))

    print("\n💾 Guardado:")
    print(f"   - Modelo: {model_path}")
    print(f"   - Features: {feat_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("===============================================")
    print("  ENTRENAMIENTO SHOCK MODEL V6 (PHYSIO-FEATURES)")
    print("===============================================\n")

    X, y = build_dataset_from_wfdb()
    clf = train_shock_model_v6(X, y)
    save_model_and_metadata(clf, FEATURE_NAMES_V6)

    print("\n✅ Entrenamiento V6 completado.")


if __name__ == "__main__":
    main()