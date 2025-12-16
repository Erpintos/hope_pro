#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TRAIN CNN NO_SHOCK GUARDIAN (SOLO NEGATIVOS)
-------------------------------------------

Objetivo:
- Reentrenar la CNN SOLO con episodios NO_SHOCK.
- Enseñarle explícitamente:
    "TODO esto es NO_SHOCK → tu salida debe ser 0".

Bases usadas (solo NO_SHOCK):
    - nsrdb      (ritmo sinusal normal)
    - fantasia   (variabilidad fisiológica)
    - qtdb       (QT largo, ondas T raras → NO_SHOCK)
    - edb        (isquemia ST-T → NO_SHOCK)
    - incartdb   (PVCs, arritmias benignas → NO_SHOCK)

IMPORTANTE:
- NO se usan mitdb, vfdb, cudb, sddb (que contienen ritmos shockeables).
- Todas las ventanas van etiquetadas como 0.0 (NO_SHOCK).

Ventanas:
- 8 segundos a 250 Hz (2000 muestras)
- Desplazamiento: 2 segundos (500 muestras)  → solape 8s/2s
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import wfdb
import tensorflow as tf
from sklearn.model_selection import train_test_split

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ================== CONFIGURACIÓN GLOBAL ==================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHYSIONET_ROOT = ROOT / "data" / "physionet"
MODELS_DIR = ROOT / "train" / "models"

# Modelo base (el que tienes ahora mismo)
OLD_MODEL_PATH = MODELS_DIR / "pintos_shock_v8_cnn_finetuned.keras"

# Nuevo modelo (guardian de NO_SHOCK)
NEW_MODEL_PATH = MODELS_DIR / "pintos_shock_v8_cnn_noshock_guardian.keras"

FS_TARGET = 250.0
WIN_SEC = 8.0
WIN_SAMPLES = int(FS_TARGET * WIN_SEC)      # 2000 muestras
STEP_SEC = 2.0
STEP_SAMPLES = int(FS_TARGET * STEP_SEC)    # 500 muestras (solape 8s/2s)

# SOLO BASES NO_SHOCK
NO_SHOCK_DBS = [
    "nsrdb",
    "fantasia",
    "qtdb",
    "edb",
    "incartdb",
    # Si algún día añades mitdb aquí, EXCLUIR 207 y cualquier episodio shockeable.
]

MAX_RECORDS_PER_DB = 40       # nº máx de episodios por base
MAX_WINDOWS_PER_REC = 2000    # nº máx de ventanas 8s por episodio

BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 1e-5
N_WORKERS = 8  # lectura en paralelo


# ================== UTILIDADES DE CARGA ==================

def _resample_to_fs(sig: np.ndarray, fs_in: float) -> np.ndarray:
    """
    Remuestrea a FS_TARGET si hace falta, usando FFT.
    """
    sig = np.asarray(sig, dtype=np.float32).flatten()
    fs_in = float(fs_in)

    if sig.size == 0:
        return sig

    if abs(fs_in - FS_TARGET) < 1.0:
        return sig

    new_len = int(len(sig) * FS_TARGET / fs_in)
    if new_len <= 0:
        return sig

    return np.real(np.fft.irfft(np.fft.rfft(sig), n=new_len)).astype(np.float32)


def _load_record(db: str, rec: str) -> tuple[np.ndarray, float]:
    """
    Carga un episodio Physionet (primer canal) y devuelve (señal, fs).
    """
    path = str(PHYSIONET_ROOT / db / rec)
    sig, meta = wfdb.rdsamp(path)
    sig_raw = sig[:, 0].astype(np.float32)
    fs = float(meta["fs"])
    return sig_raw, fs


def _extract_windows_from_record(args):
    """
    Worker para ThreadPool: extrae ventanas 8 s (desplazamiento 2 s)
    de un episodio NO_SHOCK.

    TODAS las ventanas de este worker van etiquetadas como NO_SHOCK (0.0).
    """
    db, rec = args
    X = []

    try:
        sig_raw, fs = _load_record(db, rec)
        sig_250 = _resample_to_fs(sig_raw, fs)

        if len(sig_250) < WIN_SAMPLES:
            return [], []

        n = len(sig_250)
        count = 0

        # Ventanas 8 s, desplazamiento 2 s
        for start in range(0, n - WIN_SAMPLES, STEP_SAMPLES):
            if count >= MAX_WINDOWS_PER_REC:
                break

            w = sig_250[start:start + WIN_SAMPLES].astype(np.float32)

            # Normalización robusta (z-score)
            std = float(np.std(w))
            if std < 1e-6:
                continue

            w = (w - float(np.mean(w))) / (std + 1e-7)

            if not np.isfinite(w).all():
                continue

            X.append(w)
            count += 1

    except Exception as e:
        print(f"⚠️ Error en {db}/{rec}: {e}")
        return [], []

    # Etiquetas: TODO es NO_SHOCK (0.0)
    y = [0.0] * len(X)
    return X, y


def build_noshock_dataset():
    """
    Recorre solo bases NO_SHOCK, extrae ventanas 8s/2s y construye X, y.
    """
    tasks = []

    print("📋 Planificando lectura de bases NO_SHOCK:")
    for db in NO_SHOCK_DBS:
        db_path = PHYSIONET_ROOT / db
        if not db_path.exists():
            print(f"   ⚠️ Base no encontrada: {db}")
            continue

        recs = sorted(p.stem for p in db_path.glob("*.dat"))[:MAX_RECORDS_PER_DB]
        print(f"   {db}: {len(recs)} episodios (marcados como NO_SHOCK)")

        for r in recs:
            tasks.append((db, r))

    print(f"\n🚀 Cargando ventanas en paralelo ({len(tasks)} episodios)...")

    X_all, y_all = [], []

    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for X_rec, y_rec in ex.map(_extract_windows_from_record, tasks):
            X_all.extend(X_rec)
            y_all.extend(y_rec)

    X = np.asarray(X_all, dtype=np.float32)
    y = np.asarray(y_all, dtype=np.float32).reshape(-1, 1)

    # reshape para CNN (N, 2000, 1)
    X = X[..., None]

    print(f"\n✅ Dataset NO_SHOCK construido:")
    print(f"   Ventanas totales: {len(X)}")
    uniques, counts = np.unique(y, return_counts=True)
    print(f"   Etiquetas únicas (deben ser solo 0.0): {dict(zip(uniques.tolist(), counts.tolist()))}")

    # Limpieza final de NaNs por si acaso
    if np.isnan(X).any():
        print("⚠️ NaNs en X detectados. Aplicando nan_to_num...")
        X = np.nan_to_num(X)

    return X, y


# ================== ENTRENAMIENTO ==================

def main():
    print("🚀 TRAIN CNN NO_SHOCK GUARDIAN")
    print(f"📂 Modelo base:   {OLD_MODEL_PATH}")
    print(f"📂 Modelo salida: {NEW_MODEL_PATH}\n")

    # 1. Dataset solo NO_SHOCK
    X, y_noshock = build_noshock_dataset()
    if len(X) == 0:
        print("❌ ERROR: dataset vacío.")
        return

    # 2. Cargar modelo base
    print("\n🧠 Cargando modelo base...")
    model = tf.keras.models.load_model(str(OLD_MODEL_PATH))
    print("   Salidas del modelo:", model.output_names)

    # 3. (Opcional) Congelar capas base y dejar entrenables las últimas
    print("\n🔒 Congelando capas base (solo se ajustan las últimas)...")
    if len(model.layers) > 3:
        for layer in model.layers[:-3]:
            layer.trainable = False
        for layer in model.layers[-3:]:
            layer.trainable = True
    else:
        print("   ⚠️ Modelo muy pequeño, se dejan todas entrenables.")

    # 4. Split train/val
    idx = np.arange(len(X))
    X_train_idx, X_val_idx, y_train_noshock, y_val_noshock = train_test_split(
        idx,
        y_noshock,
        test_size=0.2,
        stratify=y_noshock if len(np.unique(y_noshock)) > 1 else None,
        random_state=42,
    )

    X_train = X[X_train_idx]
    X_val = X[X_val_idx]

    # 5. Preparar salidas para modelo multi-output:
    #    - Detectamos qué salida es binaria (dim=1) → la interpretamos como "shock".
    #    - Esa salida se entrena con y_noshock (todo 0.0).
    #    - El resto (por ejemplo "tipo") se ignoran con MSE y peso 0.0.
    y_train_dict = {}
    y_val_dict = {}
    losses = {}
    loss_weights = {}

    for i, name in enumerate(model.output_names):
        out_shape = model.outputs[i].shape
        dim = out_shape[-1] if out_shape[-1] is not None else 1

        if dim == 1:
            # Salida SHOCK: la entrenamos a 0 (NO_SHOCK)
            print(f"   -> Salida '{name}': ENTRENANDO como NO_SHOCK (Binary CE, peso 1.0)")
            y_train_dict[name] = y_train_noshock
            y_val_dict[name] = y_val_noshock
            losses[name] = "binary_crossentropy"
            loss_weights[name] = 1.0
        else:
            # Salidas auxiliares (tipo, etc.) → las ignoramos
            print(f"   -> Salida '{name}': IGNORADA (MSE, peso 0.0)")
            y_train_dict[name] = np.zeros((len(X_train), dim), dtype=np.float32)
            y_val_dict[name] = np.zeros((len(X_val), dim), dtype=np.float32)
            losses[name] = "mse"
            loss_weights[name] = 0.0

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss=losses,
        loss_weights=loss_weights,
        metrics={model.output_names[0]: ["accuracy"]},
    )

    print("\n🏋️ Empezando fine-tuning SOLO NO_SHOCK (8s / paso 2s)...")
    history = model.fit(
        X_train,
        y_train_dict,
        validation_data=(X_val, y_val_dict),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    # 6. Guardar modelo
    model.save(str(NEW_MODEL_PATH))
    print(f"\n✅ Modelo guardado como NO_SHOCK guardian: {NEW_MODEL_PATH}")


if __name__ == "__main__":
    main()
