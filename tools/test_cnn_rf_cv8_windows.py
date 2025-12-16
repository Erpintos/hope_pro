#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import wfdb
import joblib
import tensorflow as tf
from pathlib import Path
import importlib.util

# ============================
# RUTAS
# ============================
EXTRACTOR_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/dea_core/extractor_features_v7.py"

CNN_MODEL_PATH = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/models/pintos_shock_v8_cnn_shock_guardian.keras"
RF_MODEL_PATH  = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset/rf_shock_model_70_30.joblib"
SCALER_PATH    = "/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset/scaler_rf_shock.joblib"

DB_ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet")

# ============================
# CARGA EXTRACTOR V7 (28 FEATURES)
# ============================
spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7

# ============================
# REGISTROS DE TEST (LOS MISMOS)
# ============================
TEST_RECORDS = [
    ("mitdb", "100"),      # Ritmo normal
    ("mitdb", "207"),      # VFL / AIVR / zona gris
    ("vfdb", "418"),       # FV pura
    ("vfdb", "426"),       # Ritmo sinusal
    ("edb",  "e0612"),     # isquemia chunga
]

WIN_LEN = 2000   # 8 segundos a 250 Hz (como el test anterior)

# ============================
# CARGA MODELOS
# ============================
print("📦 Cargando modelos...")
cnn    = tf.keras.models.load_model(CNN_MODEL_PATH)
rf     = joblib.load(RF_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print(f"RF espera {rf.n_features_in_} features")

# ============================
# REGLA CV8 (MISMA QUE ANTES)
# ============================
def decision_cv8(p_cnn, p_rf):
    if p_cnn < 0.5:
        return "NO_SHOCK"
    if p_cnn >= 0.5 and p_rf >= 0.85:
        return "SHOCK"
    if p_cnn >= 0.5 and p_rf < 0.85:
        return "SHOCK_DEBIL"
    return "NO_SHOCK"

# ============================
# SCAN VENTANA A VENTANA
# ============================
print("\n" + "="*70)
print("🧠 SCAN VENTANA A VENTANA (CNN + RF + CV8)")
print("="*70)

for db, rec in TEST_RECORDS:
    print(f"\n==============================")
    print(f"🔬 {db}/{rec}")

    try:
        record = wfdb.rdrecord(str(DB_ROOT / db / rec))
        sig = record.p_signal[:, 0]
        fs  = float(record.fs)

        if fs != 250.0:
            print(f"   ⚠️ fs={fs}, se asume 250 Hz para este test rápido")
            fs = 250.0

        n = len(sig)
        if n < WIN_LEN:
            print(f"   ⚠️ señal demasiado corta ({n} muestras)")
            continue

        n_windows = (n - WIN_LEN) // WIN_LEN + 1
        print(f"   Ventanas de 8 s: {n_windows}")

        for w_idx in range(n_windows):
            start = w_idx * WIN_LEN
            end   = start + WIN_LEN
            t0    = start / fs
            t1    = end   / fs

            w = sig[start:end].astype(np.float32)

            # ---------- CNN ----------
            w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
            w_cnn  = w_norm.reshape(1, WIN_LEN, 1)
            cnn_out = cnn.predict(w_cnn, verbose=0)

            if isinstance(cnn_out, list):
                p_cnn = float(cnn_out[0][0][0])
            elif cnn_out.shape[-1] > 1:
                p_cnn = float(cnn_out[0][1])
            else:
                p_cnn = float(cnn_out[0][0])

            # ---------- RF ----------
            feats, _ = compute_features_v7(w, fs)
            if feats is None or len(feats) != rf.n_features_in_:
                # ventana problemática, la saltamos
                continue

            feats_norm = scaler.transform(feats.reshape(1, -1))
            probas = rf.predict_proba(feats_norm)[0]

            # Caso clásico binario: clases [0,1]
            if len(rf.classes_) == 2:
                idx_shock = list(rf.classes_).index(1)
                p_rf = float(probas[idx_shock])
            else:
                p_rf = float(probas[-1])

            # ---------- DECISIÓN CV8 ----------
            dec = decision_cv8(p_cnn, p_rf)

            # Solo mostramos donde hay “golpe” (no NO_SHOCK)
            if dec != "NO_SHOCK":
                print(f"   ventana {w_idx:04d}  [{t0:6.1f}s - {t1:6.1f}s]  "
                      f"CNN={p_cnn:6.3f}  RF={p_rf:6.3f}  -> {dec}")

    except Exception as e:
        print(f"   ❌ Error en {db}/{rec}: {e}")
        import traceback
        traceback.print_exc()

print("\n✅ Scan completado")