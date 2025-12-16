#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_cnn_rf_bigtest_v10.py

Test masivo de ventanas 2000 muestras con:
- CNN v10 (mix 60/40):   pintos_shock_v10_cnn_mix_60_40.keras
- RF shock 70/30:        rf_shock_model_70_30.joblib
- Scaler RF:             scaler_rf_shock.joblib
- Features RF:           extractor_features_v7 (28 features)

Salida:
- CSV en tools/export/brain_score_BIGTEST_v10_simple.csv

Columnas:
  db, rec, win_idx, t_ini_s, t_fin_s,
  p_cnn, p_rf, pen_score,
  df_hz, spec_power_4_10, amp_ptp_mv
"""

import os
from pathlib import Path
import numpy as np
import wfdb
import joblib
import tensorflow as tf
import importlib.util
import csv

# -------------------------
# RUTAS
# -------------------------
ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro")
DB_ROOT = ROOT / "data" / "physionet"
TOOLS_DIR = ROOT / "tools"
EXPORT_DIR = TOOLS_DIR / "export"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = EXPORT_DIR / "brain_score_BIGTEST_v10_simple.csv"

CNN_MODEL_PATH = ROOT / "train" / "models" / "pintos_shock_v10_cnn_mix_60_40.keras"
RF_MODEL_PATH  = ROOT / "train" / "rf_shock_dataset" / "rf_shock_model_70_30.joblib"
SCALER_PATH    = ROOT / "train" / "rf_shock_dataset" / "scaler_rf_shock.joblib"

EXTRACTOR_PATH = ROOT / "dea_core" / "extractor_features_v7.py"

# -------------------------
# CARGA EXTRACTOR V7 (28 feats)
# -------------------------
spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7 = extractor.FEATURE_NAMES_V7

# -------------------------
# LISTA DE REGISTROS PARA EL BIG TEST
# -------------------------
TEST_RECORDS = [
    # --- MITDB ---
    ("mitdb", "100"),
    ("mitdb", "200"),
    ("mitdb", "201"),
    ("mitdb", "203"),
    ("mitdb", "205"),
    ("mitdb", "207"),
    ("mitdb", "208"),
    ("mitdb", "232"),
    ("mitdb", "233"),
    ("mitdb", "234"),

    # --- VFDB ---
    ("vfdb", "418"),
    ("vfdb", "419"),
    ("vfdb", "420"),
    ("vfdb", "421"),
    ("vfdb", "422"),
    ("vfdb", "423"),
    ("vfdb", "424"),
    ("vfdb", "425"),

    # --- EDB ---
    ("edb", "e0105"),
    ("edb", "e0106"),
    ("edb", "e0112"),
    ("edb", "e0115"),
    ("edb", "e0202"),
    ("edb", "e0302"),
    ("edb", "e0403"),
    ("edb", "e0612"),

    # --- AFDB ---
    ("afdb", "04043"),
    ("afdb", "04048"),
    ("afdb", "04126"),
    ("afdb", "05091"),

    # --- SVDB ---
    ("svdb", "800"),
    ("svdb", "809"),
    ("svdb", "825"),
    ("svdb", "849"),

    # --- TWADB ---
    ("twadb", "twa01"),
    ("twadb", "twa02"),
    ("twadb", "twa03"),
    ("twadb", "twa04"),
    ("twadb", "twa06"),
    ("twadb", "twa08"),
    ("twadb", "twa09"),

    # --- FANTASIA ---
    ("fantasia", "f1o01"),
    ("fantasia", "f1o02"),

    # --- CUDB ---
    ("cudb", "cu01"),
    ("cudb", "cu02"),
    ("cudb", "cu03"),
    ("cudb", "cu34"),
    ("cudb", "cu35"),
]

# Ventanas fijas de 2000 muestras (como la CNN)
WIN_LEN = 2000

# -------------------------
# FUNCIONES AUXILIARES
# -------------------------
def compute_basic_spectral_metrics(sig, fs):
    """
    df_hz: frecuencia dominante (Hz)
    spec_power_4_10: proporción de potencia 4–10 Hz
    amp_ptp_mv: pico a pico (mV, aprox.)
    """
    x = np.asarray(sig, dtype=np.float32)
    x = x - np.mean(x)

    n = len(x)
    if n < 10 or fs <= 0:
        return 0.0, 0.0, 0.0

    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    fft_vals = np.fft.rfft(x)
    power = np.abs(fft_vals) ** 2

    idx_max = int(np.argmax(power))
    df_hz = float(freqs[idx_max])

    total_power = float(np.sum(power) + 1e-12)
    band_mask = (freqs >= 4.0) & (freqs <= 10.0)
    band_power = float(np.sum(power[band_mask]))
    spec_power_4_10 = band_power / total_power

    amp_ptp_mv = float((np.max(x) - np.min(x)) * 1000.0)

    return df_hz, spec_power_4_10, amp_ptp_mv


def compute_pen_simple(p_cnn, p_rf):
    """
    Pen simple: combinación global de CNN y RF.
    De momento:
        pen = 100 * (0.6 * p_cnn + 0.4 * p_rf)
    """
    return float(100.0 * (0.6 * p_cnn + 0.4 * p_rf))


# -------------------------
# CARGA MODELOS
# -------------------------
print("📦 Cargando modelos...")

cnn = tf.keras.models.load_model(str(CNN_MODEL_PATH))
rf  = joblib.load(RF_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print(f"   CNN cargada desde: {CNN_MODEL_PATH.name}")
print(f"   RF cargado desde : {RF_MODEL_PATH.name}")
print(f"   Scaler cargado   : {SCALER_PATH.name}")
print(f"   RF espera {rf.n_features_in_} features")
print(f"   Extractor V7 da  {len(FEATURE_NAMES_V7)} features\n")

if rf.n_features_in_ != len(FEATURE_NAMES_V7):
    print("⚠️  OJO: mismatch en nº de features RF vs V7.")
    print("    RF:", rf.n_features_in_, " | V7:", len(FEATURE_NAMES_V7))
    print("    Seguimos recortando/rellenando si hace falta.\n")

# -------------------------
# BUCLE PRINCIPAL
# -------------------------
rows = []

print("========================================")
print("🧪 BIG TEST CNN + RF + Pen (simple) v10")
print("========================================\n")

for db, rec in TEST_RECORDS:
    rec_path = DB_ROOT / db / rec

    if not any(rec_path.with_suffix(ext).exists() for ext in [".hea", ".dat"]):
        print(f"⚠️  {db}/{rec} no encontrado, se salta.")
        continue

    try:
        record = wfdb.rdrecord(str(rec_path))
        sig = record.p_signal[:, 0]
        fs = float(record.fs)
    except Exception as e:
        print(f"❌ Error leyendo {db}/{rec}: {e}")
        continue

    n_samples = len(sig)
    if n_samples < WIN_LEN:
        print(f"⚠️  {db}/{rec} demasiado corto ({n_samples} muestras), se salta.")
        continue

    print(f"🔬 {db}/{rec}  | fs={fs} | muestras={n_samples}")

    win_idx = 0
    # ventanas consecutivas de 2000 muestras sin solape
    for start in range(0, n_samples - WIN_LEN + 1, WIN_LEN):
        end = start + WIN_LEN
        w = sig[start:end].astype(np.float32)

        t_ini = start / fs
        t_fin = end   / fs

        # --- CNN ---
        w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
        w_cnn = w_norm.reshape(1, WIN_LEN, 1)
        out_cnn = cnn.predict(w_cnn, verbose=0)

        if isinstance(out_cnn, (list, tuple)):
            p_cnn = float(out_cnn[0][0][0])
        else:
            if out_cnn.shape[-1] > 1:
                p_cnn = float(out_cnn[0][1])
            else:
                p_cnn = float(out_cnn[0][0])

        # --- RF ---
        feats, _ = compute_features_v7(w, fs)
        if feats is None:
            win_idx += 1
            continue

        feats = np.asarray(feats, dtype=np.float32)

        if feats.shape[0] > rf.n_features_in_:
            feats_use = feats[:rf.n_features_in_]
        elif feats.shape[0] < rf.n_features_in_:
            tmp = np.zeros(rf.n_features_in_, dtype=np.float32)
            tmp[:feats.shape[0]] = feats
            feats_use = tmp
        else:
            feats_use = feats

        feats_scaled = scaler.transform(feats_use.reshape(1, -1))
        probas_rf = rf.predict_proba(feats_scaled)[0]

        classes = list(rf.classes_)
        if len(classes) == 2 and 1 in classes:
            idx1 = classes.index(1)
            p_rf = float(probas_rf[idx1])
        elif len(classes) == 1:
            p_rf = 1.0 if classes[0] == 1 else 0.0
        else:
            p_rf = float(probas_rf[-1])

        # --- MÉTRICAS ESPECTRALES BÁSICAS ---
        df_hz, spec_4_10, amp_ptp_mv = compute_basic_spectral_metrics(w, fs)

        # --- PEN SIMPLE ---
        pen = compute_pen_simple(p_cnn, p_rf)

        rows.append([
            db,
            rec,
            win_idx,
            round(t_ini, 3),
            round(t_fin, 3),
            round(p_cnn, 6),
            round(p_rf, 6),
            round(pen, 3),
            round(df_hz, 3),
            round(spec_4_10, 6),
            round(amp_ptp_mv, 3),
        ])

        win_idx += 1

    print(f"   Ventanas procesadas: {win_idx}\n")

# -------------------------
# GUARDAR CSV
# -------------------------
header = [
    "db",
    "rec",
    "win_idx",
    "t_ini_s",
    "t_fin_s",
    "p_cnn",
    "p_rf",
    "pen_score",
    "df_hz",
    "spec_power_4_10",
    "amp_ptp_mv",
]

with open(OUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print("========================================")
print("✅ BIG TEST terminado")
print(f"   Filas guardadas: {len(rows)}")
print(f"   CSV: {OUT_CSV}")
print("========================================")