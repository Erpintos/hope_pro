#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import wfdb
import joblib
import tensorflow as tf
from pathlib import Path
import importlib.util
import csv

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
OUT_CSV  = OUT_DIR / "brain_score_BIGTEST.csv"

WIN_LEN = 2000  # 8 s @ 250 Hz

# ============================
# LISTA DE EPISODIOS
# (puedes añadir / quitar)
# ============================
TEST_RECORDS = [
    # --- MITDB: normales + ritmos engañosos NO SHOCK ---
    ("mitdb", "100"),
    ("mitdb", "200"),
    ("mitdb", "201"),
    ("mitdb", "203"),
    ("mitdb", "205"),
    ("mitdb", "207"),
    ("mitdb", "208"),
    ("mitdb", "232"),
    ("mitdb", "234"),

    # --- VFDB: FV/TV de libro ---
    ("vfdb", "418"),
    ("vfdb", "419"),
    ("vfdb", "420"),
    ("vfdb", "421"),
    ("vfdb", "422"),
    ("vfdb", "424"),
    ("vfdb", "425"),

    # --- EDB: isquemia jodida ---
    ("edb", "e0105"),
    ("edb", "e0106"),
    ("edb", "e0612"),

    # --- CUDB: choques reales / torsades ---
    ("cudb", "cu01"),
    ("cudb", "cu02"),
    ("cudb", "cu03"),
    ("cudb", "cu34"),
    ("cudb", "cu35"),

    # --- FANTASIA: ritmos normales / artefacto ---
    ("fantasia", "f1o01"),
    ("fantasia", "f1o02"),
]

# ============================
# CARGA EXTRACTOR V7
# ============================
spec = importlib.util.spec_from_file_location("extractor_features_v7", EXTRACTOR_PATH)
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7    = extractor.FEATURE_NAMES_V7
IDX_RR_PATTERN      = FEATURE_NAMES_V7.index("rr_pattern_score")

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
# PESOS Y BONUS DE HZ
# ============================
W_CNN = 0.70
W_RF  = 0.30

TH_STRONG = 0.85   # score_final >= → SHOCK
TH_WEAK   = 0.60   # score_final >= → SHOCK_DEBIL

def bonus_df(df_hz: float) -> float:
    """
    BONUS SOLO POR HZ (ESTO SÍ LO TENEMOS CLARO):
      - 3–10 Hz → +0.05 (zona típica de FV/TV útil)
      - <2 o >20 Hz → -0.05 (sospecha artefacto / asistolia / ruido raro)
      - resto → 0
    """
    if 3.0 <= df_hz <= 10.0:
        return 0.05
    if df_hz < 2.0 or df_hz > 20.0:
        return -0.05
    return 0.0

def decision_from_score(score_final: float) -> str:
    if score_final >= TH_STRONG:
        return "SHOCK"
    if score_final >= TH_WEAK:
        return "SHOCK_DEBIL"
    return "NO_SHOCK"

# ============================
# SQI SIMPLE (SOLO PARA VERLO, NO PUNTÚA)
# ============================
def compute_sqi(w):
    w = np.asarray(w, dtype=np.float32)
    std = float(np.std(w))
    ptp = float(np.ptp(w))
    if std < 0.05 or ptp < 0.2:
        return 0.1
    if std > 5.0 or ptp > 10.0:
        return 0.2
    return 0.9

# ============================
# MÉTRICAS ESPECTRALES
# ============================
def spectral_metrics(w, fs=250.0):
    w = np.asarray(w, dtype=np.float32)
    n = len(w)
    if n < 10:
        return 0.0, 0.0

    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    spec  = np.fft.rfft(w * np.hanning(n))
    power = np.abs(spec)**2

    mask_band = (freqs >= 0.5) & (freqs <= 40.0)
    if not np.any(mask_band):
        df_hz = 0.0
    else:
        idx_max = np.argmax(power[mask_band])
        df_hz = float(freqs[mask_band][idx_max])

    mask_4_10 = (freqs >= 4.0) & (freqs <= 10.0)
    if not np.any(mask_4_10):
        sp_4_10 = 0.0
    else:
        sp_4_10 = float(np.sum(power[mask_4_10]))

    return df_hz, sp_4_10

# ============================
# CSV: CABECERA
# ============================
fields = [
    "db",
    "record",
    "win_idx",
    "t_start_s",
    "t_end_s",
    "p_cnn",
    "p_rf",
    "score_base",     # W_CNN * p_cnn + W_RF * p_rf
    "bonus_df",       # solo por Hz
    "score_final",    # suma recortada [0,1]
    "df_hz",
    "spec_power_4_10",
    "amp_ptp_mv",
    "instability",    # rr_pattern_score, SOLO SE VE
    "sqi",            # SOLO SE VE
    "decision",       # a partir de score_final
]

print("📝 Escribiendo CSV en:", OUT_CSV)
f_out = open(OUT_CSV, "w", newline="")
writer = csv.DictWriter(f_out, fieldnames=fields)
writer.writeheader()

total_rows = 0

# ============================
# LOOP PRINCIPAL
# ============================
for db, rec in TEST_RECORDS:
    print(f"\n🔬 Procesando {db}/{rec}")

    rec_path = DB_ROOT / db / rec
    if not rec_path.with_suffix(".hea").exists() and not rec_path.with_suffix(".dat").exists():
        print(f"   ⚠️ Registro {db}/{rec} no encontrado, se salta")
        continue

    try:
        record = wfdb.rdrecord(str(rec_path))
        sig = record.p_signal[:, 0]
        fs  = float(record.fs)

        n = len(sig)
        if n < WIN_LEN:
            print(f"   ⚠️ Señal demasiado corta ({n} muestras), se salta")
            continue

        n_windows = (n - WIN_LEN) // WIN_LEN + 1
        print(f"   Ventanas de 8 s: {n_windows}")

        for w_idx in range(n_windows):
            start = w_idx * WIN_LEN
            end   = start + WIN_LEN
            t0    = start / fs
            t1    = end   / fs

            w = sig[start:end].astype(np.float32)

            # --- CNN ---
            w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
            w_cnn  = w_norm.reshape(1, WIN_LEN, 1)
            cnn_out = cnn.predict(w_cnn, verbose=0)
            if isinstance(cnn_out, list):
                p_cnn = float(cnn_out[0][0][0])
            elif cnn_out.shape[-1] > 1:
                p_cnn = float(cnn_out[0][1])
            else:
                p_cnn = float(cnn_out[0][0])

            # --- RF ---
            feats, _ = compute_features_v7(w, fs)
            if feats is None or len(feats) != rf.n_features_in_:
                continue

            feats_scaled = scaler.transform(feats.reshape(1, -1))
            probas = rf.predict_proba(feats_scaled)[0]
            if len(rf.classes_) == 2:
                idx_shock = list(rf.classes_).index(1)
                p_rf = float(probas[idx_shock])
            else:
                p_rf = float(probas[-1])

            # --- ESPECTRO, AMP, INSTAB, SQI (observables) ---
            df_hz, sp_4_10 = spectral_metrics(w, fs=fs)
            amp_ptp = float(np.max(w) - np.min(w))
            instability = float(feats[IDX_RR_PATTERN])
            sqi = compute_sqi(w)

            # --- SCORE NUMÉRICO (CNN + RF + BONUS_HZ) ---
            score_base  = W_CNN * p_cnn + W_RF * p_rf
            b_df        = bonus_df(df_hz)
            score_final = score_base + b_df
            score_final = float(np.clip(score_final, 0.0, 1.0))

            decision = decision_from_score(score_final)

            writer.writerow({
                "db": db,
                "record": rec,
                "win_idx": w_idx,
                "t_start_s": round(t0, 3),
                "t_end_s": round(t1, 3),
                "p_cnn": p_cnn,
                "p_rf": p_rf,
                "score_base": score_base,
                "bonus_df": b_df,
                "score_final": score_final,
                "df_hz": df_hz,
                "spec_power_4_10": sp_4_10,
                "amp_ptp_mv": amp_ptp,
                "instability": instability,
                "sqi": sqi,
                "decision": decision,
            })
            total_rows += 1

    except Exception as e:
        print(f"   ❌ Error en {db}/{rec}: {e}")

f_out.close()
print("\n✅ Filas escritas:", total_rows)
print("✅ CSV generado:", OUT_CSV)
