#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrenamiento CNN V6 sobre señal cruda (ECG 8 s @ 250 Hz → 2000 muestras).

Usa el NPZ generado por build_cnn_raw_from_global.py:
    X: (N, 2000, 1)
    y: (N,)
"""

from __future__ import annotations

from pathlib import Path
import argparse

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


def build_model(input_shape=(2000, 1)) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(16, 7, padding="same", activation="relu")(inputs)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(32, 7, padding="same", activation="relu")(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(64, 7, padding="same", activation="relu")(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(128, 7, padding="same", activation="relu")(x)
    x = layers.GlobalMaxPool1D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="acc"),
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="prec"),
            tf.keras.metrics.Recall(name="rec"),
        ],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        default="cnn_windows_raw_v6_balanced.npz",
        help="NPZ con señal cruda (X, y).",
    )
    parser.add_argument(
        "--out_dir",
        default="train/models/cnn_v6_raw",
        help="Carpeta donde guardar el modelo entrenado.",
    )
    args = parser.parse_args()

    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(f"No se encuentra el NPZ: {npz_path}")

    print(f"📂 Cargando NPZ: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)

    X = data["X"]  # (N, 2000, 1)
    y = data["y"].astype("int32")

    print(f"📐 X shape: {X.shape}")
    print(f"📐 y shape: {y.shape}")
    unique, counts = np.unique(y, return_counts=True)
    print("📊 Distribución de clases:")
    for u, c in zip(unique, counts):
        print(f"   {u}: {c}")

    # Split train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n🔀 Split:")
    print(f"   Train: {X_train.shape[0]}")
    print(f"   Val:   {X_val.shape[0]}")

    # Class weights por si no está perfectamente balanceado
    classes = np.unique(y_train)
    cw_values = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw_values)}
    print("\n⚖️ class_weight:", class_weight)

    # Modelo
    model = build_model(input_shape=X_train.shape[1:])
    model.summary()

    # Callbacks
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = out_dir / "best_cnn_v6_raw.keras"

    cb_early = callbacks.EarlyStopping(
        monitor="val_auc",
        patience=5,
        mode="max",
        restore_best_weights=True,
        verbose=1,
    )
    cb_ckpt = callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    )
    cb_lr = callbacks.ReduceLROnPlateau(
        monitor="val_auc",
        factor=0.5,
        patience=2,
        mode="max",
        verbose=1,
        min_lr=1e-6,
    )

    print("\n🚀 Entrenando CNN V6 (señal cruda)...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=128,
        class_weight=class_weight,
        callbacks=[cb_early, cb_ckpt, cb_lr],
        verbose=1,
    )

    # Guardar modelo final (además del best)
    final_path = out_dir / "cnn_v6_raw_final.keras"
    model.save(final_path)
    print(f"\n💾 Modelo final guardado en: {final_path}")
    print(f"💾 Mejor modelo (por AUC) guardado en: {ckpt_path}")


if __name__ == "__main__":
    main()