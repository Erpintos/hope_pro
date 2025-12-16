#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os

# --- TURBO OPTIMIZACIÓN: Forzar uso eficiente de hilos intra/inter op ---
# (Opcional, pero ayuda en algunos sistemas)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(os.cpu_count())
os.environ["TF_NUM_INTEROP_THREADS"] = "2"

def build_cnn_full(input_shape: tuple[int, int]):
    """
    CNN 1D multisalida:
      - Entrada: (2000, 1)
      - Salidas:
          * shock (sigmoid, 0/1)
          * tipo (0=NSR, 1=ORG_FAST, 2=VT, 3=FV)
    """
    inp = layers.Input(shape=input_shape)

    x = inp
    x = layers.Conv1D(32, 7, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(64, 7, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 7, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.Conv1D(128, 5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    # Cabeza shock (binaria)
    shock_out = layers.Dense(1, activation="sigmoid", name="shock")(x)
    # Cabeza tipo (0=NSR, 1=ORG_FAST, 2=VT, 3=FV)
    tipo_out = layers.Dense(4, activation="softmax", name="tipo")(x)

    model = models.Model(inputs=inp, outputs=[shock_out, tipo_out])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss={
            "shock": "binary_crossentropy",
            "tipo": "sparse_categorical_crossentropy",
        },
        metrics={
            "shock": ["accuracy"],
            "tipo": ["accuracy"],
        },
        loss_weights={
            "shock": 1.0,
            "tipo": 0.8,
        },
    )
    return model


def main():
    ROOT = Path(__file__).resolve().parents[1]
    data_path = ROOT / "train" / "datasets" / "cnn_full_v7.npz"
    out_path = ROOT / "train" / "models" / "pintos_shock_v7_cnn_full.keras"

    print(f"📂 Cargando dataset CNN FULL: {data_path}")
    d = np.load(data_path, allow_pickle=True)

    X = d["X"].astype("float32")            # (N, 2000, 1)
    y_tipo = d["y_tipo"].astype("int32")    # (N,)
    y_shock = d["y_shock"].astype("float32")  # (N,)

    print(f"   X shape original      : {X.shape}")
    print(f"   y_shock shape original: {y_shock.shape}")
    print(f"   y_tipo shape original : {y_tipo.shape}")

    # --------------------------
    # 1) LIMPIEZA DE DATOS
    # --------------------------

    # Asegurar que y_shock sea 0/1
    y_shock = np.clip(y_shock, 0.0, 1.0)
    y_shock = (y_shock >= 0.5).astype("float32")

    # Máscara de finitos
    mask_finite = (
        np.isfinite(X).all(axis=(1, 2))
        & np.isfinite(y_shock)
        & np.isfinite(y_tipo)
    )

    # Máscara de clases válidas para tipo (0..3)
    mask_tipo = (y_tipo >= 0) & (y_tipo <= 3)

    mask = mask_finite & mask_tipo

    n_before = X.shape[0]
    X = X[mask]
    y_shock = y_shock[mask]
    y_tipo = y_tipo[mask]
    n_after = X.shape[0]

    print(f"   Ventanas válidas tras limpieza: {n_after}/{n_before}")

    # Distribución de clases
    unique_shock, counts_shock = np.unique(y_shock, return_counts=True)
    print("   Distribución y_shock:")
    for u, c in zip(unique_shock, counts_shock):
        print(f"     shock={int(u)} -> {c}")

    unique_tipo, counts_tipo = np.unique(y_tipo, return_counts=True)
    print("   Distribución y_tipo:")
    for u, c in zip(unique_tipo, counts_tipo):
        print(f"     tipo={int(u)} -> {c}")

    if X.shape[0] < 100:
        print("⚠️ Muy pocas ventanas válidas tras la limpieza. Revisa el NPZ.")
    N = X.shape[0]

    # --------------------------
    # 2) SPLIT TRAIN / VAL
    # --------------------------
    rng = np.random.default_rng(42)
    idx = np.arange(N)
    rng.shuffle(idx)

    split = int(0.8 * N)
    train_idx = idx[:split]
    val_idx = idx[split:]

    # Arrays en RAM
    X_train = X[train_idx]
    X_val = X[val_idx]
    
    # Etiquetas en dict para multi-output
    y_train_dict = {
        "shock": y_shock[train_idx],
        "tipo": y_tipo[train_idx]
    }
    y_val_dict = {
        "shock": y_shock[val_idx],
        "tipo": y_tipo[val_idx]
    }

    print(f"   Train: {X_train.shape[0]} ventanas")
    print(f"   Val  : {X_val.shape[0]} ventanas")

    # --------------------------
    # TURBO: tf.data.Dataset
    # --------------------------
    print("⚡ Preparando tf.data Pipeline (Prefetch & Cache)...")
    BATCH_SIZE = 64
    
    # Pipeline Train
    ds_train = tf.data.Dataset.from_tensor_slices((X_train, y_train_dict))
    ds_train = ds_train.shuffle(buffer_size=10000) # Shuffle rápido en RAM
    ds_train = ds_train.batch(BATCH_SIZE)
    ds_train = ds_train.cache()     # Cache en RAM tras primera época (VITAL para velocidad)
    ds_train = ds_train.prefetch(tf.data.AUTOTUNE) # Prepara el siguiente batch mientras GPU entrena

    # Pipeline Val
    ds_val = tf.data.Dataset.from_tensor_slices((X_val, y_val_dict))
    ds_val = ds_val.batch(BATCH_SIZE)
    ds_val = ds_val.cache()
    ds_val = ds_val.prefetch(tf.data.AUTOTUNE)

    # --------------------------
    # 3) MODELO
    # --------------------------
    model = build_cnn_full(input_shape=X.shape[1:])

    cb_early = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True,
        verbose=1,
    )
    cb_rlr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )

    print("🚀 Iniciando entrenamiento TURBO...")
    history = model.fit(
        ds_train, # Usamos el dataset optimizado
        validation_data=ds_val,
        epochs=40,
        # batch_size ya está en el dataset
        callbacks=[cb_early, cb_rlr],
        verbose=1,
    )

    print("\n📊 Evaluación final en VALIDACIÓN:")
    eval_res = model.evaluate(
        ds_val,
        verbose=0,
        return_dict=True,
    )
    for k, v in eval_res.items():
        try:
            print(f"   {k}: {v:.4f}")
        except Exception:
            print(f"   {k}: {v}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"\n💾 Modelo CNN FULL guardado en: {out_path}")
    print("✅ Entrenamiento CNN FULL completado.")


if __name__ == "__main__":
    main()