#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_cnn_noshock_hard_v8.py
----------------------------
Fine-tuning del NO_SHOCK guardian de la CNN con NO_SHOCK duros.

Entrada:
    cnn_noshock_hard_windows_v8.npz  (salida de build_cnn_noshock_hard_v8.py)

Modelo base:
    /Volumes/Crucial_X9/Proyecto/hope_pro/train/models/
        pintos_shock_v8_cnn_noshock_guardian.keras

Salida:
    pintos_shock_v9_cnn_noshock_guardian_hard.keras
"""

import numpy as np
import tensorflow as tf
from pathlib import Path

# -------------------------
# Paths
# -------------------------
DATA_PATH = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/cnn_noshock_hard_windows_v8.npz")

BASE_MODEL_PATH = Path(
    "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/"
    "pintos_shock_v8_cnn_noshock_guardian.keras"
)

OUT_MODEL_PATH = Path(
    "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/"
    "pintos_shock_v9_cnn_noshock_guardian_hard.keras"
)

# -------------------------
# Carga dataset
# -------------------------
print("📦 Cargando dataset NO_SHOCK duro...")
data = np.load(DATA_PATH)
X = data["X"]   # (N, 2000)
y = data["y"]   # (N,)

print("X:", X.shape, "y:", y.shape)

# Añadir canal para CNN: (N, 2000, 1)
X = X[..., np.newaxis].astype(np.float32)

# -------------------------
# Carga modelo base
# -------------------------
print("\n🧠 Cargando modelo base NO_SHOCK guardian...")
model = tf.keras.models.load_model(BASE_MODEL_PATH)

print("Salidas del modelo:", model.output_names)

if "shock" not in model.output_names:
    raise RuntimeError("El modelo no tiene salida 'shock'. Revisa la ruta del modelo base.")

# Congelar casi todo, salvo la parte alta
for layer in model.layers:
    layer.trainable = False

N_UNFREEZE = 10
for layer in model.layers[-N_UNFREEZE:]:
    layer.trainable = True

print(f"\nCapas totales: {len(model.layers)}")
print(f"Últimas {N_UNFREEZE} capas puestas en trainable=True")
model.summary()

# -------------------------
# Targets
# -------------------------
# Todas las ventanas son NO_SHOCK → etiqueta 0
y_shock = y.astype(np.float32)  # (N,)

# ⚠️ IMPORTANTE: salida 'tipo' es (None, 4) → target debe ser (N, 4)
# La ignoramos poniendo MSE con peso 0, pero la forma debe cuadrar.
n_samples = y_shock.shape[0]
y_tipo = np.zeros((n_samples, 4), dtype=np.float32)  # <-- CAMBIO CLAVE

# -------------------------
# Compilación
# -------------------------
losses = {}
loss_weights = {}
metrics = {}

for out_name in model.output_names:
    if out_name == "shock":
        losses[out_name] = tf.keras.losses.BinaryCrossentropy()
        loss_weights[out_name] = 1.0
        metrics[out_name] = ["accuracy"]
    else:
        # salida 'tipo' o similares -> ignoradas (peso 0)
        losses[out_name] = tf.keras.losses.MeanSquaredError()
        loss_weights[out_name] = 0.0
        metrics[out_name] = []

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=losses,
    loss_weights=loss_weights,
    metrics=metrics,
)

# -------------------------
# Entrenamiento
# -------------------------
print("\n🏋️ Empezando fine-tuning NO_SHOCK duro...")
history = model.fit(
    X,
    {"shock": y_shock, "tipo": y_tipo},
    validation_split=0.1,
    epochs=5,
    batch_size=128,
    shuffle=True,
    verbose=1,
)

# -------------------------
# Guardar modelo
# -------------------------
model.save(OUT_MODEL_PATH)
print(f"\n✅ Modelo NO_SHOCK duro guardado en:\n   {OUT_MODEL_PATH}")