#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_model_probs_v7.py
----------------------
Test crítico del RF V7 Base:
Verificamos si el modelo devuelve 0.0, algo distinto de 0, o valores razonables.
"""

import joblib
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "train/models/pintos_shock_v7_multibase_rf.joblib"

print(f"📂 Modelo: {MODEL_PATH}")

# ------------------------------
# Cargar modelo
# ------------------------------
model = joblib.load(MODEL_PATH)

# ------------------------------
# Features reales obtenidas de MITDB/200 (tu test anterior)
# ------------------------------
features = np.array([
    0.9915502, 0.03611111, 0.3134484, 0.4356597, 0.0601382, 0.0365,
    0.11238619, 5.214034, 0.03537692, 2.1565714, 0.41694987, 0.01152098,
    0.41714638, 0.01175009, 0.19799845, 0.0, 0.19152895, 0.0085,
    0.17401111, 0.12737978, 0.47211736, 0.00533709, 0.31852508, -2.7191274
]).reshape(1, -1)

print("\n🧪 Test Probabilidad Shock con V7 BASE…")

# ------------------------------
# Predecir
# ------------------------------
prob = float(model.predict_proba(features)[0, 1])

print(f"\n🔮 Probabilidad de Shock para MITBIH 200: {prob:.12f}")

# Interpretación rápida
if prob == 0.0:
    print("⚠️  El modelo está devolviendo 0.0 EXACTO → Sobreajuste o falta de diversidad.")
elif prob < 0.01:
    print("🔎  Probabilidad muy baja → El modelo sí diferencia y no ve shock aquí.")
elif prob < 0.5:
    print("🟡  Probabilidad media → El modelo está inseguro.")
else:
    print("🔴 Alta probabilidad → El modelo confunde MITBIH 200 con Shock.")