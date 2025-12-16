#!/usr/bin/env python3
"""
Entrenamiento modelo SHOCK V6 (RF + XGB) usando extractor_features_v6.

- Lee uno o varios .npz con ventanas de ECG.
- Auto-detecta claves típicas: X / signals / ecg, y / labels / shock_labels.
- Calcula features_v6 por ventana.
- Entrena RandomForest + (opcional) XGBoost.
- Guarda modelos en train/models/pintos_shock_v6_*.joblib
"""

from __future__ import annotations

import argparse
import glob
import os

import joblib
import numpy as np

from extractor_features_v6 import compute_features_v6

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    XGBClassifier = None


# -------------------------
# Helpers carga NPZ
# -------------------------

def load_npz_file(path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Intenta cargar un .npz y devolver (windows, labels, fs).

    windows: shape (N, L)
    labels: shape (N,)
    fs: float (si no existe, usa 250.0 por defecto)
    """
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())

    # Señal
    if "X" in keys:
        X = data["X"]
    elif "signals" in keys:
        X = data["signals"]
    elif "ecg" in keys:
        X = data["ecg"]
    elif "windows" in keys:
        X = data["windows"]
    else:
        raise ValueError(f"No encuentro array de señales en {path} (keys: {keys})")

    # Etiquetas
    if "y" in keys:
        y = data["y"]
    elif "labels" in keys:
        y = data["labels"]
    elif "shock_labels" in keys:
        y = data["shock_labels"]
    else:
        raise ValueError(f"No encuentro etiquetas en {path} (keys: {keys})")

    # Frecuencia
    if "fs" in keys:
        fs = float(data["fs"])
    else:
        fs = 250.0

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)

    if X.ndim != 2:
        X = X.reshape(len(X), -1)

    return X, y, fs


def iter_npz_files(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No hay ficheros que cumplan el patrón: {pattern}")
    for f in files:
        yield f


# -------------------------
# Construir dataset de features
# -------------------------

def build_feature_dataset(npz_pattern: str,
                          max_samples: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Recorre todos los .npz del patrón, calcula features_v6 para cada ventana.

    max_samples: si no es None, hace downsampling aleatorio global.
    """
    all_feats = []
    all_labels = []

    for path in iter_npz_files(npz_pattern):
        print(f"⚙️  Procesando NPZ: {path}")
        X, y, fs = load_npz_file(path)

        for i in range(len(X)):
            ecg = X[i]
            feats, _ = compute_features_v6(ecg, fs)
            all_feats.append(feats)
            all_labels.append(y[i])

    Xf = np.vstack(all_feats)
    yf = np.array(all_labels, dtype=int)

    if max_samples is not None and Xf.shape[0] > max_samples:
        idx = np.random.choice(Xf.shape[0], size=max_samples, replace=False)
        Xf = Xf[idx]
        yf = yf[idx]

    print(f"✅ Dataset features V6: X={Xf.shape}, y={yf.shape}")
    return Xf, yf


# -------------------------
# Entrenamiento
# -------------------------

def train_models(X: np.ndarray,
                 y: np.ndarray,
                 out_rf: str,
                 out_xgb: str | None = None):

    print("📊 Split train/val...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # RF
    print("🌲 Entrenando RandomForest V6...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train, y_train)

    print("📈 RF - Validación:")
    y_pred = rf.predict(X_val)
    print(classification_report(y_val, y_pred, digits=3))

    os.makedirs(os.path.dirname(out_rf), exist_ok=True)
    joblib.dump(rf, out_rf)
    print(f"💾 RF guardado en: {out_rf}")

    # XGB opcional
    if out_xgb is not None and HAS_XGB:
        print("⚡ Entrenando XGBoost V6...")
        xgb = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
            tree_method="hist",
        )
        xgb.fit(X_train, y_train)

        print("📈 XGB - Validación:")
        y_pred_x = xgb.predict(X_val)
        print(classification_report(y_val, y_pred_x, digits=3))

        joblib.dump(xgb, out_xgb)
        print(f"💾 XGB guardado en: {out_xgb}")
    elif out_xgb is not None and not HAS_XGB:
        print("⚠️ XGBoost no instalado; solo se ha entrenado RF.")


# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Entrenar modelo SHOCK V6 (RF + XGB).")
    parser.add_argument(
        "--npz_pattern",
        type=str,
        required=True,
        help="Patrón glob de .npz (ej. 'train/data/*.npz')",
    )
    parser.add_argument(
        "--out_rf",
        type=str,
        default="train/models/pintos_shock_v6_rf.joblib",
    )
    parser.add_argument(
        "--out_xgb",
        type=str,
        default="train/models/pintos_shock_v6_xgb.joblib",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Límite de ventanas totales (downsample global).",
    )

    args = parser.parse_args()

    Xf, yf = build_feature_dataset(args.npz_pattern, max_samples=args.max_samples)
    train_models(Xf, yf, out_rf=args.out_rf, out_xgb=args.out_xgb)


if __name__ == "__main__":
    main()