#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCRIPT DE FINE-TUNING V8 (FIX NAN DEFINITIVO - MSE)
Ubicación: hope_pro/train/train_cnn_finetune.py
"""

import os
import sys
import numpy as np
import wfdb
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from concurrent.futures import ThreadPoolExecutor

# Configuración de logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ================== CONFIGURACIÓN ==================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))

PHYSIONET_ROOT = ROOT / "data" / "physionet"
MODELS_DIR = ROOT / "train" / "models"
OLD_MODEL_PATH = MODELS_DIR / "pintos_shock_v7_cnn_full.keras"
NEW_MODEL_PATH = MODELS_DIR / "pintos_shock_v8_cnn_finetuned.keras"

FS_TARGET = 250.0
WIN_SAMPLES = int(FS_TARGET * 8.0) # 2000 muestras

# Parámetros 
LEARNING_RATE = 1e-5 
BATCH_SIZE = 64    
EPOCHS = 10 

# Selección de datos
NO_SHOCK_DBS = ["nsrdb", "edb", "qtdb", "fantasia", "incartdb"]
MAX_EPS_NO_SHOCK = 25 

SHOCK_DBS = ["vfdb", "cudb", "sddb"]
MAX_EPS_SHOCK = 30 

# ================== MOTOR DE CARGA ==================

def process_record(args):
    db, rec, label = args
    X, y = [], []
    try:
        path = str(PHYSIONET_ROOT / db / rec)
        sig, meta = wfdb.rdsamp(path)
        sig = sig[:, 0].flatten().astype(np.float32)
        fs = float(meta["fs"])

        if abs(fs - FS_TARGET) >= 1.0:
            new_len = int(len(sig) * FS_TARGET / fs)
            sig = np.real(np.fft.irfft(np.fft.rfft(sig), n=new_len)).astype(np.float32)

        step = WIN_SAMPLES // 2
        max_windows_per_rec = 2000 
        
        for i in range(0, len(sig) - WIN_SAMPLES, step):
            if len(X) >= max_windows_per_rec: break
            w = sig[i : i+WIN_SAMPLES]
            
            # BLINDAJE 1: Evitar NaN en la normalización
            std = np.std(w)
            if std < 1e-6: continue 
            w = (w - np.mean(w)) / (std + 1e-7)
            
            # BLINDAJE 2: Si por lo que sea queda algún NaN, lo saltamos
            if np.isnan(w).any(): continue

            X.append(w); y.append(label)
    except: pass
    return X, y

def load_data():
    tasks = []
    print("📋 Planificando lectura de datos...")
    
    for db in NO_SHOCK_DBS:
        recs = sorted([p.stem for p in (PHYSIONET_ROOT/db).glob("*.dat")])[:MAX_EPS_NO_SHOCK]
        for r in recs: tasks.append((db, r, 0))
    
    for db in SHOCK_DBS:
        recs = sorted([p.stem for p in (PHYSIONET_ROOT/db).glob("*.dat")])[:MAX_EPS_SHOCK]
        for r in recs: tasks.append((db, r, 1))

    print(f"🚀 Cargando {len(tasks)} episodios en PARALELO...")
    X_all, y_all = [], []
    
    with ThreadPoolExecutor(max_workers=8) as exc:
        results = exc.map(process_record, tasks)
        for x, y_lbl in results:
            X_all.extend(x); y_all.extend(y_lbl)

    X_arr = np.array(X_all).astype(np.float32)[..., None] 
    y_arr = np.array(y_all).astype(np.float32).reshape(-1, 1)
    
    # BLINDAJE 3: Limpieza final de NaN en el dataset entero
    if np.isnan(X_arr).any():
        print("⚠️ Advertencia: Encontrados NaNs en los datos de entrada. Limpiando...")
        X_arr = np.nan_to_num(X_arr)

    return X_arr, y_arr

# ================== MAIN ==================

def main():
    print("🚀 ENTRENAMIENTO V8 (FIX NAN - MSE MODE)")
    
    # 1. Cargar Datos
    X, y_shock = load_data()
    print(f"📊 Dataset: {len(X)} ventanas")
    if len(X) == 0: return print("❌ Error: Sin datos.")

    # 2. Cargar Modelo V7
    print("\n🧠 Cargando modelo V7...")
    model = tf.keras.models.load_model(OLD_MODEL_PATH)

    # 3. PREPARAR SALIDAS (FIX MATEMÁTICO)
    print(f"🔧 Salidas detectadas: {model.output_names}")
    
    indices = np.arange(len(X))
    X_train_idx, X_val_idx, y_train_shock, y_val_shock = train_test_split(
        indices, y_shock, test_size=0.2, stratify=y_shock
    )
    
    X_train = X[X_train_idx]
    X_val = X[X_val_idx]

    y_train_dict = {}
    y_val_dict = {}
    losses = {}
    loss_weights = {}

    for i, name in enumerate(model.output_names):
        shape = model.outputs[i].shape
        dim = shape[-1] if shape[-1] is not None else 1

        if dim == 1: 
            # SALIDA SHOCK (Binaria) -> Usamos Binary Crossentropy
            print(f"   -> Salida '{name}': ENTRENANDO (Peso 1.0)")
            y_train_dict[name] = y_train_shock
            y_val_dict[name] = y_val_shock
            losses[name] = 'binary_crossentropy'
            loss_weights[name] = 1.0 
        else:
            # SALIDA TIPO (Ignorada) -> Usamos MSE (IMPORTANTE: Evita NaN con ceros)
            print(f"   -> Salida '{name}': IGNORANDO (Usando MSE, Peso 0.0)")
            y_train_dict[name] = np.zeros((len(X_train), dim))
            y_val_dict[name] = np.zeros((len(X_val), dim))
            losses[name] = 'mse' 
            loss_weights[name] = 0.0 

    # 4. Compilar
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    
    model.compile(
        optimizer=optimizer,
        loss=losses,
        loss_weights=loss_weights,
        metrics={model.output_names[0]: 'accuracy'} 
    )

    # 5. Entrenar
    print("\n🏋️ Iniciando Fine-Tuning...")
    # Verificar que no haya NaNs antes de empezar
    if np.isnan(X_train).any():
        print("⛔ ERROR CRÍTICO: NaNs detectados justo antes de fit(). Abortando.")
        return

    model.fit(
        X_train, 
        y_train_dict, 
        validation_data=(X_val, y_val_dict), 
        epochs=EPOCHS, 
        batch_size=BATCH_SIZE, 
        verbose=1
    )

    model.save(NEW_MODEL_PATH)
    print(f"\n✅ Modelo guardado: {NEW_MODEL_PATH}")

if __name__ == "__main__":
    main()
