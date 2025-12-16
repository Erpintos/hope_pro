#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "train"
MODELS_DIR = TRAIN_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

X_PATH = TRAIN_DIR / "features_v8p_X.npy"
Y_PATH = TRAIN_DIR / "features_v8p_y.npy"
OUT_PATH = MODELS_DIR / "pintos_shock_v8p_rf_master.joblib"


def train_rf_v8p(n_jobs: int | None = None):
    print(f"📥 Cargando features:\n  X = {X_PATH}\n  y = {Y_PATH}")
    X = np.load(X_PATH)
    y = np.load(Y_PATH)

    print(f"✅ Shapes: X={X.shape}, y={y.shape}")

    if n_jobs is None:
        n_jobs = -1  # usa todos los cores

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=n_jobs,
        class_weight="balanced_subsample",
        random_state=27,
    )

    print("🧠 Entrenando RandomForest V8P...")
    rf.fit(X, y)
    print("✅ Entrenamiento completado.")

    bundle = {"rf": rf, "meta": {"version": "v8p", "features": X.shape[1]}}
    joblib.dump(bundle, OUT_PATH)
    print(f"💾 Modelo guardado en: {OUT_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--turbo",
        action="store_true",
        help="Usar todos los cores disponibles (n_jobs=-1).",
    )
    args = parser.parse_args()

    n_jobs = -1 if args.turbo else None
    train_rf_v8p(n_jobs=n_jobs)


if __name__ == "__main__":
    main()