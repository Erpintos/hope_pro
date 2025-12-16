import numpy as np
import wfdb
from pathlib import Path
import joblib
import tensorflow as tf
import importlib.util
import csv

# ============================
# RUTAS
# ============================
ROOT = Path("/Volumes/Crucial_X9/Proyecto/hope_pro")
DB_ROOT = ROOT / "data" / "physionet"
MODEL_DIR = ROOT / "train" / "models"
RF_DIR = ROOT / "train" / "rf_shock_dataset"
OUT_DIR = ROOT / "tools" / "export"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CNN_MODEL_PATH = MODEL_DIR / "pintos_shock_v10_cnn_mix_60_40.keras"
RF_MODEL_PATH  = RF_DIR / "rf_shock_model_70_30.joblib"
SCALER_PATH    = RF_DIR / "scaler_rf_shock.joblib"

# ============================
# EXTRACTOR FEATURES V7
# ============================
EXTRACTOR_PATH = ROOT / "dea_core" / "extractor_features_v7.py"
spec = importlib.util.spec_from_file_location("extractor_features_v7", str(EXTRACTOR_PATH))
extractor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extractor)

compute_features_v7 = extractor.compute_features_v7

# ============================
# PARÁMETROS DE VENTANA
# ============================
TARGET_FS = 250.0
WIN_S = 8.0
WIN_LEN = int(TARGET_FS * WIN_S)  # 2000 muestras

# ============================
# REGISTROS FOCUS
# ============================
FOCUS_RECORDS = [
    ("mitdb", "203"),
    ("mitdb", "208"),
    ("mitdb", "233"),
    ("edb",  "e0612"),
    ("twadb", "twa08"),
]

# ============================
# HELPERS
# ============================
def resample_to_target(sig, fs_orig, fs_target=TARGET_FS):
    """
    Re-muestrea la señal a fs_target usando wfdb.processing.resample_sig.
    En tu versión: devuelve (sig_res, time_res).
    """
    import wfdb.processing as wproc

    sig = np.asarray(sig, dtype=np.float32)

    if float(fs_orig) == float(fs_target):
        return sig, float(fs_orig)

    sig_res, t_res = wproc.resample_sig(sig, fs_orig, fs_target)
    return sig_res.astype(np.float32), float(fs_target)


def compute_basic_metrics(w, fs):
    """
    df_hz, spec_power_4_10, amp_ptp_mv, instability, sqi
    """
    w = np.asarray(w, dtype=np.float32)
    n = len(w)

    # Amplitud pico-pico (mV si la señal está en mV; si no, proporcional)
    amp_ptp_mv = float((np.max(w) - np.min(w)) * 1000.0)

    # Espectro
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(w)) ** 2
    total_power = float(np.sum(spec) + 1e-9)

    # Dominant frequency en 0.5–12 Hz
    mask_band = (freqs >= 0.5) & (freqs <= 12.0)
    if np.any(mask_band):
        idx = np.argmax(spec[mask_band])
        df_hz = float(freqs[mask_band][idx])
    else:
        df_hz = 0.0

    # Potencia relativa 4–10 Hz
    mask_4_10 = (freqs >= 4.0) & (freqs <= 10.0)
    if np.any(mask_4_10):
        spec_power_4_10 = float(np.sum(spec[mask_4_10]) / total_power)
    else:
        spec_power_4_10 = 0.0

    # "Instability": variancia del derivado / variancia señal (capado en 1)
    dv = np.diff(w)
    var_w = float(np.var(w) + 1e-9)
    var_dv = float(np.var(dv))
    instability = float(min(1.0, var_dv / var_w))

    # SQI muy simple [0.1, 0.9]
    if not np.isfinite(w).all():
        sqi = 0.1
    else:
        sqi = 0.9
        # saturación
        sat_frac = float(np.mean((w >= 4.0) | (w <= -4.0)))
        if sat_frac > 0.01:
            sqi -= 0.4
        # ruido (saltos grandes)
        mad_dv = np.median(np.abs(dv)) + 1e-6
        noisy_frac = float(np.mean(np.abs(dv) > 5 * mad_dv))
        if noisy_frac > 0.2:
            sqi -= 0.3
        sqi = float(max(0.1, min(0.9, sqi)))

    return df_hz, spec_power_4_10, amp_ptp_mv, instability, sqi


def bonus_from_df(df_hz):
    """
    Bonus por banda 'buena' VF-like.
    """
    if 3.0 <= df_hz <= 10.0:
        return 0.05
    elif 0.5 <= df_hz < 3.0:
        return -0.05
    else:
        return 0.0


def decision_cv8(p_cnn, p_rf):
    """
    Regla CV8 clásica con probabilidades:
      - CNN < 0.5 → NO_SHOCK
      - CNN >= 0.5 y RF >= 0.85 → SHOCK
      - CNN >= 0.5 y RF < 0.85 → SHOCK_DEBIL
    """
    if p_cnn < 0.5:
        return "NO_SHOCK"
    if p_cnn >= 0.5 and p_rf >= 0.85:
        return "SHOCK"
    return "SHOCK_DEBIL"


# ============================
# CARGA MODELOS
# ============================
print("Cargando modelos...")
cnn = tf.keras.models.load_model(str(CNN_MODEL_PATH))
rf = joblib.load(RF_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print(f"   CNN: {CNN_MODEL_PATH.name}")
print(f"   RF : {RF_MODEL_PATH.name} (n_features_in_={rf.n_features_in_})")

if rf.n_features_in_ != 28:
    print("⚠️ RF NO está en 28 features, ojo (extractor v7 da 28).")

# ============================
# LOOP PRINCIPAL
# ============================
out_csv = OUT_DIR / "brain_score_FOCUS_v10.csv"

with open(out_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "db", "rec", "win_idx", "t_ini_s", "t_fin_s",
        "p_cnn", "p_rf",
        "score_base", "bonus_df", "score_final",
        "df_hz", "spec_power_4_10", "amp_ptp_mv",
        "instability", "sqi",
        "decision"
    ])

    for db, rec_name in FOCUS_RECORDS:
        try:
            print(f"\n🔬 {db}/{rec_name}")
            rec_path = DB_ROOT / db / rec_name

            # wfdb se apaña solo con .hea/.dat
            rec = wfdb.rdrecord(str(rec_path))
            sig = rec.p_signal[:, 0].astype(np.float32)
            fs_orig = float(rec.fs)

            sig_res, fs_res = resample_to_target(sig, fs_orig, TARGET_FS)

            n = len(sig_res)
            n_windows = n // WIN_LEN
            if n_windows == 0:
                print(f"   ⚠️ Señal demasiado corta tras resample: {n} muestras")
                continue

            print(f"   fs_orig={fs_orig} | fs_res={fs_res} | muestras={n} | ventanas={n_windows}")

            for k in range(n_windows):
                start = k * WIN_LEN
                end = start + WIN_LEN
                w = sig_res[start:end]

                # ---------- CNN ----------
                w_norm = (w - np.mean(w)) / (np.std(w) + 1e-9)
                w_cnn = w_norm.reshape(1, WIN_LEN, 1)

                out_cnn = cnn.predict(w_cnn, verbose=0)
                if isinstance(out_cnn, list):
                    p_cnn = float(out_cnn[0][0][0])
                elif out_cnn.shape[-1] > 1:
                    # suponiendo clase 1 = SHOCK
                    p_cnn = float(out_cnn[0][1])
                else:
                    p_cnn = float(out_cnn[0][0])

                # ---------- RF ----------
                p_rf = float("nan")
                feats, dbg = compute_features_v7(w, fs_res)

                if feats is not None:
                    feats = np.asarray(feats, dtype=np.float32).ravel()

                    if feats.shape[0] != rf.n_features_in_:
                        print(
                            f"      ⚠️ RF features length={feats.shape[0]} "
                            f"pero RF espera {rf.n_features_in_}. {db}/{rec_name} ventana {k} -> RF=NaN"
                        )
                    else:
                        feats_norm = scaler.transform(feats.reshape(1, -1))
                        probas = rf.predict_proba(feats_norm)[0]

                        if len(rf.classes_) == 2:
                            idx_shock = list(rf.classes_).index(1)
                            p_rf = float(probas[idx_shock])
                        elif len(rf.classes_) == 1:
                            # entrenado con una sola clase
                            p_rf = 1.0 if rf.classes_[0] == 1 else 0.0
                        else:
                            # fallback raro
                            p_rf = float(probas[-1])

                # ---------- MÉTRICAS ESPECTRALES / MORFOLÓGICAS ----------
                df_hz, spec_p_4_10, amp_ptp_mv, instability, sqi = compute_basic_metrics(w, fs_res)

                # ---------- SCORE (70% CNN, 30% RF) + BONUS DF ----------
                if np.isnan(p_rf):
                    score_base = p_cnn   # si RF no está, usamos solo CNN
                else:
                    score_base = 0.7 * p_cnn + 0.3 * p_rf

                bonus_df = bonus_from_df(df_hz)
                score_final = score_base + bonus_df

                # ---------- DECISIÓN CV8 CLÁSICA ----------
                # si p_rf es NaN, lo tratamos como 0.0 para CV8
                p_rf_for_decision = 0.0 if np.isnan(p_rf) else p_rf
                decision = decision_cv8(p_cnn, p_rf_for_decision)

                t_ini_s = start / fs_res
                t_fin_s = end / fs_res

                writer.writerow([
                    db,
                    rec_name,
                    k,
                    round(t_ini_s, 3),
                    round(t_fin_s, 3),
                    round(p_cnn, 6),
                    round(p_rf, 6) if np.isfinite(p_rf) else "",
                    round(score_base, 6),
                    round(bonus_df, 6),
                    round(score_final, 6),
                    round(df_hz, 3),
                    round(spec_p_4_10, 6),
                    round(amp_ptp_mv, 3),
                    round(instability, 6),
                    round(sqi, 3),
                    decision,
                ])

        except Exception as e:
            print(f"   ❌ Error en {db}/{rec_name}: {e}")

print(f"\n✅ CSV FOCUS guardado en: {out_csv}")