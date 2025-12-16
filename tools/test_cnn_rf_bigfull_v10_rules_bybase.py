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
# PARÁMETROS
# ============================
TARGET_FS = 250.0
WIN_S = 8.0
WIN_LEN = int(TARGET_FS * WIN_S)

# Bases que quieres procesar
DB_LIST = ["mitdb", "vfdb", "edb", "afdb", "svdb", "twadb", "fantasia", "cudb", "sddb"]

# ============================
# HELPERS
# ============================
def resample_to_target(sig, fs_orig, fs_target=TARGET_FS):
    """
    Resamplea la señal a fs_target usando wfdb.processing.resample_sig.
    Devuelve: sig_resampleada, fs_target.
    """
    import wfdb.processing as wproc
    if fs_orig == fs_target:
        return sig.astype(np.float32), fs_orig

    sig_res, t_res = wproc.resample_sig(sig, fs_orig, fs_target)
    return sig_res.astype(np.float32), fs_target


def compute_basic_metrics(w, fs):
    """
    df_hz, spec_power_4_10, amp_ptp_mv, instability, sqi
    """
    w = np.asarray(w, dtype=np.float32)
    n = len(w)

    # --- AMPLITUD ROBUSTA ---
    amp_ptp_mv = compute_amp_ptp_mv(w)

    # --- ESPECTRO / SPEC-POWER 4–10 Hz ---
    freqs, psd = welch(
        w,
        fs=fs,
        window="hann",
        nperseg=min(n, int(fs * 2)),
        noverlap=int(fs),
        detrend="constant",
        scaling="density",
    )
    total_power = float(np.trapz(psd, freqs) + 1e-12)

    # df_hz: frecuencia dominante 0.5–12 Hz
    mask_band = (freqs >= 0.5) & (freqs <= 12.0)
    if np.any(mask_band):
        idx = np.argmax(psd[mask_band])
        df_hz = float(freqs[mask_band][idx])
    else:
        df_hz = 0.0

    # spec_power_4_10: % energía en 4–10 Hz
    mask_4_10 = (freqs >= 4.0) & (freqs <= 10.0)
    if np.any(mask_4_10):
        band_power = float(np.trapz(psd[mask_4_10], freqs[mask_4_10]))
        spec_power_4_10 = float(100.0 * band_power / total_power)
    else:
        spec_power_4_10 = 0.0

    # --- INSTABILITY ---
    dv = np.diff(w)
    var_w = float(np.var(w) + 1e-9)
    var_dv = float(np.var(dv))
    instability = float(min(1.0, var_dv / var_w))  # 0 = estable, ~1 = muy caótico

    import numpy as np
    from scipy.signal import find_peaks

def get_rr_intervals_ms(ecg_window, fs):
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs or not np.isfinite(w).all():
        return np.array([])

    min_height = np.percentile(np.abs(w), 75)
    min_dist = int(fs * 0.20)  # ≥200 ms

    peaks, _ = find_peaks(np.abs(w), height=min_height, distance=min_dist)
    if len(peaks) < 2:
        return np.array([])

    rr_samples = np.diff(peaks)
    rr_ms = (rr_samples / fs) * 1000.0
    return rr_ms

def compute_sdnn(ecg_window, fs):
    rr_ms = get_rr_intervals_ms(ecg_window, fs)
    if rr_ms.size < 2:
        return np.nan
    return float(np.std(rr_ms, ddof=1))

    # --- SQI simple ---
    if not np.isfinite(w).all():
        sqi = 0.1
    else:
        sqi = 0.9
        sat_frac = float(np.mean((w >= 4.0) | (w <= -4.0)))
        if sat_frac > 0.01:
            sqi -= 0.4
        mad_dv = np.median(np.abs(dv)) + 1e-6
        noisy_frac = float(np.mean(np.abs(dv) > 5 * mad_dv))
        if noisy_frac > 0.2:
            sqi -= 0.3
        sqi = float(max(0.1, min(0.9, sqi)))

    return df_hz, spec_power_4_10, amp_ptp_mv, instability, sqi

    def compute_sdnn_from_rr(rr_intervals_samples, fs):
    rr = np.asarray(rr_intervals_samples, float)
    if rr.size < 2:
        return np.nan
    rr_ms = (rr / fs) * 1000.0
    return float(np.std(rr_ms, ddof=1))

# ============================
# NIVEL BASE RF+CNN
# ============================
def base_level_from_scores(p_cnn, p_rf):
    """
    Mezcla tipo 70% RF / 30% CNN para decidir el nivel base (0,1,2).
    """
    if not np.isfinite(p_rf):
        p_rf = 0.5
    if not np.isfinite(p_cnn):
        p_cnn = 0.5

    s = 0.7 * p_rf + 0.3 * p_cnn

    if s < 0.30:
        return 0, s        # NO_SHOCK base
    elif s < 0.75:
        return 1, s        # SHOCK_DEBIL base
    else:
        return 2, s        # SHOCK base


# ============================
# MOTOR DE REGLAS
# ============================
def apply_rule_engine(level0, p_cnn, p_rf, df_hz, spec_p, amp_ptp, instability, sqi):
    """
    Aplica reglas sobre df_hz, spec_power_4_10, amp_ptp, instability, sqi.
    Devuelve nivel final 0/1/2.
    """
    level = int(level0)
    penalty_flags = 0

    # --- df_hz ---
    if df_hz < 1.0:
        level -= 2
        penalty_flags += 1
    elif df_hz < 3.0:
        level -= 1
        penalty_flags += 1
    elif 3.0 <= df_hz <= 4.0:
        pass
    elif 4.0 < df_hz <= 8.0:
        level += 1
    else:  # >8 Hz → sospecha ruido fino / artefacto
        level -= 1
        penalty_flags += 1

    # --- spec_power_4_10 ---
    if spec_p < 0.20:
        level -= 2
        penalty_flags += 1
    elif spec_p < 0.40:
        level -= 1
        penalty_flags += 1
    elif spec_p < 0.50:
        pass
    else:  # >= 0.50
        level += 1

    # --- amp_ptp_mv ---
    if amp_ptp < 0.5:
        level -= 1
        penalty_flags += 1
    elif amp_ptp > 5.0:
        level += 1

    # --- instability ---
    if instability < 0.15:
        level -= 1
        penalty_flags += 1
    elif instability > 0.60:
        level += 1

    # --- SQI ---
    if sqi < 0.20:
        level -= 2
        penalty_flags += 1
    elif sqi < 0.50:
        level -= 1
        penalty_flags += 1
    elif sqi > 0.80 and p_rf >= 0.80:
        level += 1

    # Regla de seguridad: si hay muchas banderas rojas y partíamos de NO_SHOCK / SHOCK_DEBIL,
    # tiramos a NO_SHOCK.
    if penalty_flags >= 2 and level0 <= 1:
        level = 0

    # Limitar a [0,2]
    if level < 0:
        level = 0
    if level > 2:
        level = 2

    return level


def level_to_label(level):
    if level <= 0:
        return "NO_SHOCK"
    elif level == 1:
        return "SHOCK_DEBIL"
    else:
        return "SHOCK"


# ============================
# MAIN
# ============================
def main():
    print("Cargando modelos...")
    cnn = tf.keras.models.load_model(str(CNN_MODEL_PATH))
    rf = joblib.load(RF_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    print(f"   CNN cargada: {CNN_MODEL_PATH.name}")
    print(f"   RF cargado : {RF_MODEL_PATH.name} (n_features_in_={rf.n_features_in_})")

    for db in DB_LIST:
        db_path = DB_ROOT / db
        if not db_path.exists():
            print(f"⚠️  Base no encontrada: {db_path} -> se ignora")
            continue

        hea_files = sorted(db_path.glob("*.hea"))
        if not hea_files:
            print(f"⚠️  Sin registros .hea en {db_path}")
            continue

        out_csv = OUT_DIR / f"brain_score_v10_rules_{db}.csv"
        print(f"\n📂 Base {db} -> {len(hea_files)} registros")
        print(f"   → CSV: {out_csv.name}")

        with open(out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
            "db", "rec", "win_idx", "t_ini_s", "t_fin_s",
            "p_cnn", "p_rf",
            "score_base", "bonus_df", "score_final",
            "df_hz", "df_conf",
            "spec_power_4_10", "amp_ptp_mv",
            "instability", "sqi",
            "decision"
        ])

            for hea in hea_files:
                rec_name = hea.stem
                try:
                    print(f"   🔬 {db}/{rec_name}")
                    rec = wfdb.rdrecord(str(db_path / rec_name))
                    sig = rec.p_signal[:, 0].astype(np.float32)
                    fs = float(rec.fs)

                    # Resampleo a 250 Hz
                    sig_res, fs_res = resample_to_target(sig, fs, TARGET_FS)

                    n = len(sig_res)
                    n_windows = n // WIN_LEN
                    if n_windows == 0:
                        print(f"      ⚠️ Señal demasiado corta ({n} muestras) -> se salta")
                        continue

                    # Ventanas [n_windows, WIN_LEN]
                    windows = sig_res[: n_windows * WIN_LEN].reshape(n_windows, WIN_LEN)

                    # Normalización para CNN
                    means = windows.mean(axis=1, keepdims=True)
                    stds = windows.std(axis=1, keepdims=True) + 1e-9
                    windows_norm = (windows - means) / stds
                    windows_norm = windows_norm[..., np.newaxis]  # (n_windows, WIN_LEN, 1)

                    # CNN
                    out_cnn = cnn.predict(windows_norm, verbose=0, batch_size=128)
                    if isinstance(out_cnn, list):
                        p_cnn_all = out_cnn[0][:, 0]
                    elif out_cnn.shape[-1] > 1:
                        p_cnn_all = out_cnn[:, 1]
                    else:
                        p_cnn_all = out_cnn[:, 0]
                    p_cnn_all = np.asarray(p_cnn_all, dtype=np.float32)

                    # Métricas básicas + features RF
                    df_list, spec_list, amp_list, instab_list, sqi_list = [], [], [], [], []
                    feats_list = []

                    for k in range(n_windows):
                        w = windows[k]
                        df_hz, spec_p, amp_ptp, instab, sqi = compute_basic_metrics(w, fs_res)
                        df_list.append(df_hz)
                        spec_list.append(spec_p)
                        amp_list.append(amp_ptp)
                        instab_list.append(instab)
                        sqi_list.append(sqi)

                        try:
                            feats, dbg = compute_features_v7(w, fs_res)
                            feats = np.asarray(feats, dtype=np.float32).reshape(-1)
                            if feats.shape[0] != rf.n_features_in_:
                                feats_row = np.full(rf.n_features_in_, np.nan, dtype=np.float32)
                            else:
                                feats_row = feats
                        except Exception:
                            feats_row = np.full(rf.n_features_in_, np.nan, dtype=np.float32)

                        feats_list.append(feats_row)

                    feats_arr = np.vstack(feats_list)  # (n_windows, 28)
                    p_rf_all = np.full(n_windows, np.nan, dtype=np.float32)
                    valid_mask = np.isfinite(feats_arr).all(axis=1)

                    if valid_mask.any():
                        feats_valid = feats_arr[valid_mask]
                        feats_valid_norm = scaler.transform(feats_valid)
                        probas = rf.predict_proba(feats_valid_norm)
                        classes = rf.classes_

                        if len(classes) == 2:
                            if 1 in classes:
                                idx_1 = list(classes).index(1)
                            else:
                                idx_1 = 1
                            p_rf_all[valid_mask] = probas[:, idx_1]
                        elif len(classes) == 1:
                            if classes[0] == 1:
                                p_rf_all[valid_mask] = 1.0
                            else:
                                p_rf_all[valid_mask] = 0.0
                        else:
                            p_rf_all[valid_mask] = probas[:, -1]

                    # Escribir ventanas
                    for k in range(n_windows):
                        start = k * WIN_LEN
                        end = start + WIN_LEN
                        t_ini = start / fs_res
                        t_fin = end / fs_res

                        p_cnn = float(p_cnn_all[k])
                        p_rf = float(p_rf_all[k]) if np.isfinite(p_rf_all[k]) else float("nan")

                        level_base, score_mix = base_level_from_scores(p_cnn, p_rf)

                        df_hz = float(df_list[k])
                        spec_p = float(spec_list[k])
                        amp_ptp = float(amp_list[k])
                        instab = float(instab_list[k])
                        sqi = float(sqi_list[k])

                        level_final = apply_rule_engine(
                            level_base, p_cnn, p_rf,
                            df_hz, spec_p, amp_ptp,
                            instab, sqi
                        )
                        decision = level_to_label(level_final)

                        writer.writerow([
                            db,
                            rec_name,
                            k,
                            round(t_ini_s, 3),
                            round(t_fin_s, 3),
                            round(p_cnn, 6),
                            round(p_rf, 6),
                            round(score_base, 6),
                            round(bonus_df, 6),
                            round(score_final, 6),
                            round(df_hz, 3),
                            round(df_conf, 3),
                            round(spec_p_4_10, 6),
                            round(amp_ptp_mv, 3),
                            round(instability, 6),
                            round(sqi, 3),
                            decision,
                        ])

                except Exception as e:
                    print(f"   ❌ Error en {db}/{rec_name}: {e}")

    print("\n✅ CSV por base generados en tools/export/")


if __name__ == "__main__":
    main()