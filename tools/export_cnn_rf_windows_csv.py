#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import wfdb
import joblib
import tensorflow as tf
from pathlib import Path
import importlib.util
import csv
import os

# ============================
# RUTAS
# ============================
ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro")

EXTRACTOR_PATH = ROOT / "dea_core" / "extractor_features_v7.py"
CNN_MODEL_PATH = ROOT / "train" / "models" / "pintos_shock_v8_cnn_shock_guardian.keras"
RF_MODEL_PATH  = ROOT / "train" / "rf_shock_dataset" / "rf_shock_model_70_30.joblib"
SCALER_PATH    = ROOT / "train" / "rf_shock_dataset" / "scaler_rf_shock.joblib"
DB_ROOT        = ROOT / "data" / "physionet"

OUT_DIR  = ROOT / "tools" / "exports"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV  = OUT_DIR / "cnn_rf_windows_100_207_424_0612.csv"

# ============================
# CARGA EXTRACTOR V7
# ============================
spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7    = extractor.FEATURE_NAMES_V7

# Índice de rr_pattern_score dentro de V7
try:
    IDX_RR_PATTERN = FEATURE_NAMES_V7.index("rr_pattern_score")
except ValueError:
    IDX_RR_PATTERN = None

# ============================
# REGISTROS QUE PEDISTE
# ============================
TEST_RECORDS = [
    ("mitdb", "100"),
    ("mitdb", "207"),
    ("vfdb",  "424"),
    ("edb",   "e0612"),
]

WIN_LEN = 2000  # 8 s a 250 Hz

# ============================
# CARGA MODELOS
# ============================
print("📦 Cargando modelos...")
cnn    = tf.keras.models.load_model(str(CNN_MODEL_PATH))
rf     = joblib.load(RF_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print(f"RF espera {rf.n_features_in_} features")
print(f"Extractor V7 produce {len(FEATURE_NAMES_V7)} features")

# ============================
# REGLA CV8 (MISMA LÓGICA)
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
# CEREBRO: VETO FINAL
# ============================
def brain_veto(decision, df_hz, sqi):
    """
    Veto simple de ejemplo:
      - Si decisión es SHOCK pero:
          * df_hz < 2 Hz  (frecuencia demasiado baja para FV/TV)
        o * df_hz > 15 Hz (ruido muy rápido / artefacto)
        o * sqi < 0.5     (mala calidad de señal)
        -> veto = 1 (bloquear descarga)
      - En cualquier otro caso -> veto = 0
    """
    if decision == "SHOCK":
        if (df_hz < 2.0) or (df_hz > 15.0) or (sqi < 0.5):
            return 1
    return 0

# ============================
# SQI SIMPLE
# ============================
def compute_sqi(w):
    """
    SQI muy sencillo:
      - Normaliza la ventana
      - Penaliza señales casi planas o extremadamente saturadas
      - Devuelve valor entre 0 y 1 (aprox)
    """
    w = np.asarray(w, dtype=np.float32)
    std = float(np.std(w))
    ptp = float(np.max(w) - np.min(w) + 1e-9)

    # std y ptp en rangos razonables
    # estos umbrales son heurísticos, los afinas luego
    if std < 0.05 or ptp < 0.2:
        return 0.1  # casi línea plana / muy baja amplitud
    if std > 5.0 or ptp > 10.0:
        return 0.2  # probablemente saturación / artefacto bruto

    # valor "medio bueno" si está en rango razonable
    return 0.9

# ============================
# MÉTRICAS ESPECTRALES
# ============================
def spectral_metrics(w, fs=250.0):
    """
    Devuelve:
      - df_hz: frecuencia dominante (Hz)
      - spec_power_4_10: potencia en banda 4-10 Hz
    """
    w = np.asarray(w, dtype=np.float32)
    n = len(w)
    if n < 10:
        return 0.0, 0.0

    # FFT
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    spec  = np.fft.rfft(w * np.hanning(n))
    power = np.abs(spec)**2

    # frecuencia dominante global (0.5–40 Hz aprox)
    mask_band = (freqs >= 0.5) & (freqs <= 40.0)
    if not np.any(mask_band):
        df_hz = 0.0
    else:
        idx_max = np.argmax(power[mask_band])
        df_hz = float(freqs[mask_band][idx_max])

    # potencia 4–10 Hz
    mask_4_10 = (freqs >= 4.0) & (freqs <= 10.0)
    if not np.any(mask_4_10):
        sp_4_10 = 0.0
    else:
        sp_4_10 = float(np.sum(power[mask_4_10]))

    return df_hz, sp_4_10

# ============================
# PREPARAR CSV
# ============================
fields = [
    "db",
    "record",
    "win_idx",
    "t_start_s",
    "t_end_s",
    "shock_score",
    "df_hz",
    "spec_power_4_10",
    "amp_ptp_mv",
    "instability",
    "sqi",
    "RCP_flag",
    "decision",
    "veto",
]

print(f"📝 Escribiendo CSV en: {OUT_CSV}")
f_out = open(OUT_CSV, "w", newline="")
writer = csv.DictWriter(f_out, fieldnames=fields)
writer.writeheader()

# ============================
# SCAN POR VENTANAS
# ============================
for db, rec in TEST_RECORDS:
    print(f"\n🔬 Procesando {db}/{rec}")

    try:
        rec_path = DB_ROOT / db / rec
        record = wfdb.rdrecord(str(rec_path))
        sig = record.p_signal[:, 0]
        fs  = float(record.fs)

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

            # ---------------- CNN ----------------
            w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
            w_cnn  = w_norm.reshape(1, WIN_LEN, 1)
            cnn_out = cnn.predict(w_cnn, verbose=0)

            if isinstance(cnn_out, list):
                p_cnn = float(cnn_out[0][0][0])
            elif cnn_out.shape[-1] > 1:
                p_cnn = float(cnn_out[0][1])
            else:
                p_cnn = float(cnn_out[0][0])

            shock_score = p_cnn  # definición para este CSV

            # ---------------- RF ----------------
            feats, dbg = compute_features_v7(w, fs)
            if feats is None or len(feats) != rf.n_features_in_:
                # ventana problemática: la saltamos
                continue

            feats_scaled = scaler.transform(feats.reshape(1, -1))
            probas = rf.predict_proba(feats_scaled)[0]

            if len(rf.classes_) == 2:
                idx_shock = list(rf.classes_).index(1)
                p_rf = float(probas[idx_shock])
            else:
                p_rf = float(probas[-1])

            # ---------------- MÉTRICAS EXTRA ----------------
            df_hz, sp_4_10 = spectral_metrics(w, fs=fs)
            amp_ptp = float(np.max(w) - np.min(w))
            sqi = compute_sqi(w)

            if IDX_RR_PATTERN is not None:
                instability = float(feats[IDX_RR_PATTERN])
            else:
                instability = 0.0

            RCP_flag = 0  # aquí no hay RCP, offline

            # ---------------- DECISIÓN + VETO ----------------
            decision = decision_cv8(p_cnn, p_rf)
            veto = brain_veto(decision, df_hz, sqi)

            row = {
                "db": db,
                "record": rec,
                "win_idx": w_idx,
                "t_start_s": round(t0, 3),
                "t_end_s": round(t1, 3),
                "shock_score": shock_score,
                "df_hz": df_hz,
                "spec_power_4_10": sp_4_10,
                "amp_ptp_mv": amp_ptp,
                "instability": instability,
                "sqi": sqi,
                "RCP_flag": RCP_flag,
                "decision": decision,
                "veto": veto,
            }

            writer.writerow(row)

    except Exception as e:
        print(f"   ❌ Error en {db}/{rec}: {e}")
        import traceback
        traceback.print_exc()

f_out.close()
print("\n✅ CSV generado:", OUT_CSV)