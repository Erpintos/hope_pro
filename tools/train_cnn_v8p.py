#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Entrenamiento CNN V8P
---------------------
Carga los ECG brutos, genera tensores (2000 muestras),
entrena una CNN simple y guarda el modelo en:

    train/models/pintos_shock_v8p_cnn_full.keras
"""

from __future__ import annotations
import numpy as np
import sys
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

# ----------------------------------------------------
# Rutas base
# ----------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "train" / "raw_v8p"
MODEL_OUT = ROOT / "train" / "models" / "pintos_shock_v8p_cnn_full.keras"

RAW_DIR.mkdir(parents=True, exist_ok=True)
(MODEL_OUT.parent).mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# Cargar dataset
# ----------------------------------------------------
X_path = ROOT / "train" / "raw_v8p_X.npy"
y_path = ROOT / "train" / "raw_v8p_y.npy"

if not X_path.exists() or not y_path.exists():
    print("❌ No existe raw_v8p_X.npy o raw_v8p_y.npy")
    print("Primero debes ejecutar extract_raw_v8p.py")
    sys.exit(1)

print("📥 Cargando dataset CNN V8P...")
X = np.load(X_path)
y = np.load(y_path)

print(f"Shapes: X={X.shape}, y={y.shape}")

# ----------------------------------------------------
# Modelo CNN simple
# ----------------------------------------------------
def build_cnn():
    inp = layers.Input(shape=(2000, 1))

    x = layers.Conv1D(32, 7, activation="relu", padding="same")(inp)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inp, out)
    model.compile(
        loss="binary_crossentropy",
        optimizer=tf.keras.optimizers.Adam(1e-3),
        metrics=["accuracy"],
    )
    return model

# ----------------------------------------------------
# Entrenar
# ----------------------------------------------------
model = build_cnn()

print("🧠 Entrenando CNN V8P...")
history = model.fit(
    X,
    y,
    validation_split=0.1,
    epochs=25,
    batch_size=64,
    verbose=1,
)

# ----------------------------------------------------
# Guardar modelo
# ----------------------------------------------------
model.save(str(MODEL_OUT))
print(f"✅ Modelo guardado en: {MODEL_OUT}")