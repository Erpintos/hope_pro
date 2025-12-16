#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_cnn_rf_shock_windows_v9.py

Test SOLO SHOCK (todas las ventanas) con:
- CNN v9 NO_SHOCK hard guardian
- RF_SHOCK 70/30 (28 features + scaler)
- score_base = 0.7 * p_cnn + 0.3 * p_rf
- bonus_df (Hz)
- score_final = score_base + bonus_df
- df_hz, spec_power_4_10, amp_ptp_mv, instability, sqi
- decisión CV8 (NO_SHOCK / SHOCK_DEBIL / SHOCK)
"""

import numpy as np
import wfdb
import joblib
import tensorflow as tf
from pathlib import Path
import csv
from scipy.signal import welch

# ============================
# RUTAS
# ============================
ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro")
DB_ROOT = ROOT / "data" / "physionet"

CNN_MODEL_PATH = ROOT / "train" / "models" / "pintos_shock_v9_cnn_noshock_guardian_hard.keras"
RF_MODEL_PATH  = ROOT / "train" / "rf_shock_dataset" / "rf_shock_model_70_30.joblib"
SCALER_PATH    = ROOT / "train" / "rf_shock_dataset" / "scaler_rf_shock.joblib"

EXTRACTOR_PATH = ROOT / "dea_core" / "extractor_features_v7.py"

OUT_CSV = ROOT / "tools" / "brain_score_SHOCKONLY_v9.csv"

# ============================
# EPISODIOS SHOCK PARA TEST
# ============================
# Lista "limpia": solo episodios claramente SHOCK + el 207
TEST_SHOCK = [
    ("mitdb", "207"),

    ("vfdb", "418"),
    ("vfdb", "419"),
    ("vfdb", "420"),
    ("vfdb", "421"),
    ("vfdb", "422"),
    ("vfdb", "424"),
    ("vfdb", "425"),

    ("cudb", "cu01"),
    ("cudb", "cu02"),
    ("cudb", "cu03"),
    ("cudb", "cu34"),
    ("cudb", "cu35"),
]

WIN_LEN = 2000  # 2000 muestras (5.556 s a 360 Hz, 8 s a 250 Hz)

# ============================
# CARGA EXTRACTOR V7 (28 features)
# ============================
import importlib.util
spec = importlib.util.spec_from_file_location("extractor_features_v7", str(EXTRACTOR_PATH))
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7
FEATURE_NAMES_V7 = extractor.FEATURE_NAMES_V7

# ============================
# HELPERS ESPECTRALES
# ============================
def compute_spectral_features(w, fs):
    """
    Devuelve:
      df_hz            -> frecuencia dominante (Hz)
      spec_power_4_10  -> potencia en 4-10 Hz
    """
    w = np.asarray(w, dtype=np.float32)
    fs = float(fs)

    if w.size < 10:
        return 0.0, 0.0

    nperseg = min(1024, len(w))
    f, Pxx = welch(w, fs=fs, nperseg=nperseg)

    # Dominant frequency en 0.5–20 Hz
    mask_df = (f >= 0.5) & (f <= 20.0)
    if not np.any(mask_df):
        df_hz = 0.0
    else:
        idx = np.argmax(Pxx[mask_df])
        df_hz = float(f[mask_df][idx])

    # Potencia 4–10 Hz
    mask_4_10 = (f >= 4.0) & (f <= 10.0)
    if np.any(mask_4_10):
        spec_power_4_10 = float(np.trapz(Pxx[mask_4_10], f[mask_4_10]))
    else:
        spec_power_4_10 = 0.0

    return df_hz, spec_power_4_10


def compute_instability(w):
    """
    Medida simple de inestabilidad:
    |RMS(primera mitad) - RMS(segunda)| / RMS_total
    """
    w = np.asarray(w, dtype=np.float32)
    n = len(w)
    if n < 4:
        return 0.0
    mid = n // 2
    a = w[:mid]
    b = w[mid:]
    rms_a = np.sqrt(np.mean(a * a) + 1e-9)
    rms_b = np.sqrt(np.mean(b * b) + 1e-9)
    rms_t = np.sqrt(np.mean(w * w) + 1e-9)
    return float(abs(rms_a - rms_b) / rms_t)


def compute_sqi(w):
    """
    SQI muy simple: 1 - (proporción de muestras saturadas).
    Aquí no saturamos, así que ≈0.9 fijo (para tener algo en la columna).
    """
    return 0.9


# ============================
# REGLA BONUS POR df_hz
# ============================
def bonus_df_from_dfhz(df_hz: float) -> float:
    """
    Misma idea que en el BIGTEST:
      - df < 2 Hz o > 10 Hz  → -0.05 (muy lejos de banda "FV útil")
      - 2–3 Hz               →  0.00 (zona gris)
      - 3–10 Hz              → +0.05 (banda "buena" de FV/TV)
    """
    if df_hz < 2.0 or df_hz > 10.0:
        return -0.05
    elif df_hz < 3.0:
        return 0.0
    else:
        return 0.05


# ============================
# REGLA DE DECISIÓN CV8
# ============================
def decision_cv8(p_cnn: float, p_rf: float, score_final: float) -> str:
    """
    Mantenemos la CV8 original (solo con CNN/RF), usando score_final
    para desempates si hace falta.
    """
    # Caso claro NO_SHOCK por CNN
    if p_cnn < 0.5:
        return "NO_SHOCK"

    # CNN ve shock. Miramos RF y score_final
    if p_rf >= 0.85 and score_final >= 0.80:
        return "SHOCK"

    # CNN alta pero RF más bajo → SHOCK_DEBIL
    return "SHOCK_DEBIL"


# ============================
# MAIN
# ============================
def main():
    print("📦 Cargando modelos...")
    cnn = tf.keras.models.load_model(str(CNN_MODEL_PATH))
    rf  = joblib.load(str(RF_MODEL_PATH))
    scaler = joblib.load(str(SCALER_PATH))

    print(f"📊 RF espera {rf.n_features_in_} features")
    print(f"📊 Extractor V7 produce {len(FEATURE_NAMES_V7)} features")

    if rf.n_features_in_ != len(FEATURE_NAMES_V7):
        print("⚠️  OJO: RF y V7 no casan en nº de features")
        return

    print("\n=================================================================")
    print("🧪 TEST SHOCK ONLY v9 (todas las ventanas)")
    print("=================================================================\n")

    out_f = open(OUT_CSV, "w", newline="")
    writer = csv.writer(out_f)

    # Cabecera CSV
    writer.writerow([
        "db", "record", "win_idx", "t_start_s", "t_end_s",
        "p_cnn", "p_rf",
        "score_base", "bonus_df", "score_final",
        "df_hz", "spec_power_4_10", "amp_ptp_mv",
        "instability", "sqi",
        "decision"
    ])

    for db, rec in TEST_SHOCK:
        print(f"🔬 {db}/{rec}")
        rec_path = DB_ROOT / db / rec

        try:
            record = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print(f"   ❌ Error leyendo {db}/{rec}: {e}")
            continue

        sig = record.p_signal[:, 0]
        fs = record.fs

        n = len(sig)
        n_windows = n // WIN_LEN
        if n_windows == 0:
            print(f"   ⚠️  Señal demasiado corta ({n} muestras)")
            continue

        for w_idx in range(n_windows):
            start = w_idx * WIN_LEN
            end = start + WIN_LEN
            w = sig[start:end].astype(np.float32)

            # Tiempo real de la ventana
            window_s = WIN_LEN / fs
            t_start = w_idx * window_s
            t_end   = t_start + window_s

            # --- CNN ---
            w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
            w_cnn = w_norm.reshape(1, WIN_LEN, 1)
            out_cnn = cnn.predict(w_cnn, verbose=0)

            if isinstance(out_cnn, list):
                p_cnn = float(out_cnn[0][0][0])
            elif out_cnn.shape[-1] > 1:
                p_cnn = float(out_cnn[0][1])
            else:
                p_cnn = float(out_cnn[0][0])

            # --- RF (28 features) ---
            feats, _ = compute_features_v7(w, fs)
            if feats is None or len(feats) != len(FEATURE_NAMES_V7):
                # ventana rara, la marcamos como 0
                p_rf = 0.0
                df_hz = 0.0
                spec_power_4_10 = 0.0
                amp_ptp_mv = float(np.ptp(w)) * 1000.0
                instab = compute_instability(w)
                sqi = compute_sqi(w)
                score_base = 0.7 * p_cnn + 0.3 * p_rf
                bonus_df = bonus_df_from_dfhz(df_hz)
                score_final = score_base + bonus_df
                decision = decision_cv8(p_cnn, p_rf, score_final)

            else:
                feats_scaled = scaler.transform(feats.reshape(1, -1))
                probas = rf.predict_proba(feats_scaled)[0]
                if len(rf.classes_) == 2:
                    idx1 = list(rf.classes_).index(1)
                    p_rf = float(probas[idx1])
                elif len(rf.classes_) == 1 and rf.classes_[0] == 1:
                    p_rf = 1.0
                else:
                    p_rf = float(probas[-1])

                # --- features "cerebro" ---
                df_hz, spec_power_4_10 = compute_spectral_features(w, fs)
                amp_ptp_mv = float(np.ptp(w)) * 1000.0
                instab = compute_instability(w)
                sqi = compute_sqi(w)

                # --- score base + bonus df ---
                score_base = 0.7 * p_cnn + 0.3 * p_rf
                bonus_df = bonus_df_from_dfhz(df_hz)
                score_final = score_base + bonus_df

                decision = decision_cv8(p_cnn, p_rf, score_final)

            writer.writerow([
                db, rec, w_idx, t_start, t_end,
                p_cnn, p_rf,
                score_base, bonus_df, score_final,
                df_hz, spec_power_4_10, amp_ptp_mv,
                instab, sqi,
                decision
            ])

    out_f.close()
    print(f"\n✅ CSV SHOCK ONLY generado en: {OUT_CSV}\n")


if __name__ == "__main__":
    main()