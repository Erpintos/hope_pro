#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import importlib.util

# ============================
# RUTAS
# ============================
BASE_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset")
X_WIN_PATH = BASE_DIR / "X_windows.npy"
Y_LBL_PATH = BASE_DIR / "y_labels.npy"

# Carga directa del extractor V7 desde dea_core
EXTRACTOR_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/dea_core/extractor_features_v7.py"
spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7 = extractor.FEATURE_NAMES_V7

print(f"Ventanas desde: {X_WIN_PATH}")
print(f"Etiquetas desde: {Y_LBL_PATH}")

X_win = np.load(X_WIN_PATH)
y = np.load(Y_LBL_PATH)

print(f"Ventanas cargadas: {X_win.shape} Etiquetas: {y.shape}")

n_samples, win_len = X_win.shape
print(f"Longitud de ventana: {win_len} muestras")
print(f"Nº de clases -> SHOCK: {np.sum(y==1)} | NO_SHOCK: {np.sum(y==0)}")

# ============================
# EXTRACCIÓN DE FEATURES V7
# ============================
X_feats = []
y_valid = []

for i, w in enumerate(X_win):
    fs = 250.0  # ya hemos remuestreado a 250 Hz en build_rf_shock_windows.py
    feats, _ = compute_features_v7(w, fs)

    if feats is None or len(feats) != len(FEATURE_NAMES_V7):
        # ventana problemática, se descarta
        continue

    X_feats.append(feats)
    y_valid.append(y[i])

    if (i+1) % 100000 == 0:
        print(f"Procesadas {i+1}/{n_samples} ventanas...")

X_feats = np.array(X_feats, dtype=np.float32)
y_valid = np.array(y_valid, dtype=np.int8)

print(f"Features generadas: {X_feats.shape}")
print(f"Etiquetas finales: {y_valid.shape}")
print(f"Nº de features por ventana: {X_feats.shape[1]}")
print(f"Debe ser {len(FEATURE_NAMES_V7)}  -> len(FEATURE_NAMES_V7) = {len(FEATURE_NAMES_V7)}")

# ============================
# ESCALADO
# ============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_feats)

# Guardado final
joblib.dump(X_scaled, BASE_DIR / "X_rf_shock.joblib")
joblib.dump(y_valid, BASE_DIR / "y_rf_shock.joblib")
joblib.dump(scaler, BASE_DIR / "scaler_rf_shock.joblib")

print("✅ Features RF_SHOCK V7 guardadas.")
print(f"   X_rf_shock: {X_scaled.shape}")
print(f"   y_rf_shock: {y_valid.shape}")
print(f"   SHOCK: {np.sum(y_valid==1)} | NO_SHOCK: {np.sum(y_valid==0)}")
