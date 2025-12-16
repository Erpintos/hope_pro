#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrenamiento CNN V6 sobre señal cruda (8s, 2000 muestras, fs=250Hz)
- Usa NPZ balanceado: cnn_windows_raw_v6_balanced.npz
- Normaliza CADA ventana (Z-score por ventana)
- Split train/val estratificado
"""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers


def build_cnn_model(input_shape=(2000, 1)) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape, name="input_layer")

    x = layers.Conv1D(32, kernel_size=7, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=7, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="pintos_shock_v6_cnn_raw")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npz",
        default="cnn_windows_raw_v6_balanced.npz",
        help="NPZ con X (N,2000,1) e y (N,)",
    )
    parser.add_argument(
        "--out",
        default="train/models/pintos_shock_v6_cnn_raw.keras",
        help="Ruta de salida del modelo",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=320)
    args = parser.parse_args()

    npz_path = Path(args.npz).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"📂 Cargando NPZ: {npz_path}")
    data = np.load(npz_path)

    X = data["X"]  # (N, 2000, 1)
    y = data["y"]  # (N,)

    # --- FILTRAR VENTANAS PLANAS (std=0 EN TODA LA VENTANA) ---
    stds = X.std(axis=(1,2))   # <= importante, 3D
    mask = stds > 1e-6

    print(f"🧹 Eliminadas ventanas planas: {np.sum(~mask)}")

    X = X[mask]
    y = y[mask]

    print("   X shape:", X.shape)
    print("   y shape:", y.shape)
    print("   Clases:", {int(v): int((y == v).sum()) for v in [0, 1]})

    # --------- SHUFFLE + NORMALIZACIÓN POR VENTANA ---------
    print("🔀 Barajando dataset...")
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    X = X[idx].astype("float32")
    y = y[idx].astype("float32")

    print("🧼 Normalizando cada ventana (Z-score por ventana)...")
    # X: (N, 2000, 1)
    # mean,std por muestra dentro de cada ventana
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + 1e-8
    X = (X - mean) / std

    # sanity check
    print("   Post-normalización:")
    print("   media global ~", float(X.mean()), "  std global ~", float(X.std()))

    # --------- TRAIN / VAL SPLIT ESTRATIFICADO ---------
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("\n📊 Split:")
    print("   Train X:", X_train.shape, " y:", y_train.shape)
    print("   Val   X:", X_val.shape, " y:", y_val.shape)
    print(
        "   Train clases:",
        {int(v): int((y_train == v).sum()) for v in [0, 1]},
    )
    print(
        "   Val clases:",
        {int(v): int((y_val == v).sum()) for v in [0, 1]},
    )

    # --------- MODELO ---------
    model = build_cnn_model(input_shape=X_train.shape[1:])
    print("\n🧠 Resumen del modelo CNN:")
    model.summary()

    # --------- CALLBACKS ---------
    cb_early = callbacks.EarlyStopping(
        monitor="val_auc",
        patience=5,
        mode="max",
        restore_best_weights=True,
        verbose=1,
    )

    cb_ckpt = callbacks.ModelCheckpoint(
        filepath=str(out_path),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    # --------- ENTRENAMIENTO ---------
    print("\n🚀 Entrenando CNN V6 sobre señal cruda normalizada...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[cb_early, cb_ckpt],
        shuffle=True,
        verbose=2,
    )

        # ---------------------------------------------------------
    # 🏎️ CARGA DE DATOS TURBO (float32 + vectorizado)
    # ---------------------------------------------------------
    print("📂 Cargando NPZ (Modo Rápido)...")
    data = np.load(args.npz)

    # 1) Convertir a float32 (mucho más rápido y menos RAM)
    X = data["X"].astype(np.float32)
    y = data["y"]
    print(f"   Raw Shape: {X.shape}")

    # 2) Limpieza vectorizada de ventanas planas / corruptas
    print("🧹 Limpiando señales planas...")
    stds = np.std(X, axis=1, keepdims=True)
    valid_mask = (stds > 1e-6) & (~np.isnan(stds))
    valid_mask = valid_mask.flatten()

    if not np.all(valid_mask):
        n_drop = len(y) - np.sum(valid_mask)
        print(f"   ⚠️ Eliminando {n_drop} ventanas corruptas/planas.")
        X = X[valid_mask]
        y = y[valid_mask]
        stds = stds[valid_mask]

    # 3) Normalización Z-score vectorizada
    print("⚖️  Normalizando (Z-Score)...")
    means = np.mean(X, axis=1, keepdims=True)
    X -= means
    X /= (stds + 1e-9)

    # 4) Mezclar datos (shuffle)
    print("🔀 Mezclando...")
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    X = X[idx]
    y = y[idx]

    print(f"✅ Datos Listos: {X.shape} | Tipo: {X.dtype}")
    # ---------------------------------------------------------

    print(f"\n💾 Mejor modelo guardado en: {out_path}")


if __name__ == "__main__":
    main()