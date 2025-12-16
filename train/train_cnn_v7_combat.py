#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_cnn_v7_combat.py
----------------------
Entrena la CNN COMBAT V7 a partir de:

    train/datasets/cnn_combat_v7.npz

Salva el modelo en:

    train/models/pintos_shock_v7_cnn_combat.keras

Salidas del modelo:
    - shock (binario 0/1)
    - tipo  (4 clases: NSR, ORG_FAST, VT, FV)
"""

from __future__ import annotations
from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers


def build_cnn_combat(input_len: int = 2000) -> tf.keras.Model:
    """
    CNN 1D sencilla pero decente para COMBAT:
      - Entrada: (2000, 1)
      - Cabeza 1: shock (sigmoid)
      - Cabeza 2: tipo  (softmax 4 clases)
    """
    inp = layers.Input(shape=(input_len, 1), name="ecg_raw")

    x = layers.Conv1D(32, kernel_size=7, padding="same", activation="relu")(inp)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)

    shared = layers.Dense(64, activation="relu", name="shared_dense")(x)

    out_shock = layers.Dense(1, activation="sigmoid", name="shock")(shared)
    out_tipo = layers.Dense(4, activation="softmax", name="tipo")(shared)

    model = models.Model(inputs=inp, outputs=[out_shock, out_tipo], name="cnn_v7_combat")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss={
            "shock": "binary_crossentropy",
            "tipo": "sparse_categorical_crossentropy",
        },
        loss_weights={
            "shock": 1.0,   # la decisión de shock pesa más
            "tipo": 0.5,    # tipo de ritmo como apoyo morfológico
        },
        metrics={
            "shock": ["accuracy"],
            "tipo": ["accuracy"],
        },
    )

    return model


def main():
    root = Path(__file__).resolve().parents[1]
    data_path = (root / "train" / "datasets" / "cnn_combat_v7.npz").resolve()
    out_path = (root / "train" / "models" / "pintos_shock_v7_cnn_combat.keras").resolve()

    print(f"📂 Cargando dataset CNN COMBAT: {data_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"No encuentro el dataset: {data_path}")

    d = np.load(data_path, allow_pickle=True)
    X = d["X"]              # (N, 2000, 1)
    y_shock = d["y_shock"]  # (N,)
    y_tipo = d["y_tipo"]    # (N,)

    N = X.shape[0]
    print(f"   X shape      : {X.shape}")
    print(f"   y_shock shape: {y_shock.shape}")
    print(f"   y_tipo shape : {y_tipo.shape}")
    print(f"   N muestras   : {N}")

    if N < 10:
        print("⚠️ Dataset muy pequeño. Esto es solo un smoke-test de la arquitectura.")
    # -------------------------------------------------
    # Train / Val split simple (80/20)
    # -------------------------------------------------
    rng = np.random.default_rng(42)
    idx = np.arange(N)
    rng.shuffle(idx)

    split = int(0.8 * N)
    idx_train = idx[:split]
    idx_val = idx[split:]

    X_train = X[idx_train]
    y_shock_train = y_shock[idx_train]
    y_tipo_train = y_tipo[idx_train]

    X_val = X[idx_val]
    y_shock_val = y_shock[idx_val]
    y_tipo_val = y_tipo[idx_val]

    print(f"   Train: {X_train.shape[0]}  |  Val: {X_val.shape[0]}")

    # -------------------------------------------------
    # Modelo
    # -------------------------------------------------
    model = build_cnn_combat(input_len=X.shape[1])
    model.summary()

    # -------------------------------------------------
    # Callbacks
    # -------------------------------------------------
    ckpt_path = (root / "train" / "models" / "tmp_cnn_combat_best.keras").resolve()
    ckpt_cb = callbacks.ModelCheckpoint(
        filepath=str(ckpt_path),
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        verbose=1,
    )

    early_cb = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_cb = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    )

    batch_size = 8 if N < 128 else 32
    epochs = 200

    print(f"🧠 Entrenando CNN COMBAT (epochs={epochs}, batch_size={batch_size})...")
    t0 = time.time()

    history = model.fit(
        X_train,
        {"shock": y_shock_train, "tipo": y_tipo_train},
        validation_data=(X_val, {"shock": y_shock_val, "tipo": y_tipo_val}),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[ckpt_cb, early_cb, reduce_cb],
        verbose=2,
    )

    dt = time.time() - t0
    print(f"⏱️ Tiempo total de entrenamiento: {dt:.1f} s")

    # -------------------------------------------------
    # Evaluación rápida
    # -------------------------------------------------
    print("\n📈 Evaluación final en todo el dataset (train + val):")
    eval_res = model.evaluate(
        X,
        {"shock": y_shock, "tipo": y_tipo},
        verbose=0,
        return_dict=True,
    )
    for k, v in eval_res.items():
        print(f"   {k}: {v:.4f}")

    # -------------------------------------------------
    # Guardar modelo definitivo
    # -------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    print(f"\n💾 Modelo CNN COMBAT guardado en: {out_path}")

    # Si el checkpoint es diferente, opcionalmente podrías borrar el tmp,
    # pero no es obligatorio.
    print("✅ Entrenamiento CNN COMBAT completado.")


if __name__ == "__main__":
    main()