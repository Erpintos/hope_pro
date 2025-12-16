import numpy as np
import wfdb
import joblib
import os

from detector_lite_5players import (
    detect_r_peaks_hamiltonlite,
    detect_r_peaks_neurokitlite,
    detect_r_peaks_christovlite,
    detect_r_peaks_gilbertlite,
)
from mmd_aamt_lite import run_mmdlite
from dmacs_sqi_lite import run_dmacslite
from erpintos_features import build_features_for_record


# -------------------------------------------------------
# Cargar Erpintos V2
# -------------------------------------------------------
MODEL_PATH_V2 = "erpintos_v2_rf_from_csv.joblib"
DATA_V2 = joblib.load(MODEL_PATH_V2)
MODEL_V2 = DATA_V2["model"]
FEATURE_COLS_V2 = DATA_V2["feature_cols"]

# -------------------------------------------------------
# DMACS seguro
# -------------------------------------------------------
def safe_run_dmacslite(ecg, fs):
    try:
        try:
            peaks, env, sqi = run_dmacslite(ecg, fs)
        except ValueError:
            peaks, env = run_dmacslite(ecg, fs)
            sqi = np.ones_like(ecg)
        return peaks, env, sqi
    except:
        return np.array([], dtype=int), np.zeros_like(ecg), np.ones_like(ecg)


# -------------------------------------------------------
# QTDB loader
# -------------------------------------------------------
QTDB_BEAT_SYMBOLS = ['N','L','R','/','A','a','J','e']

def load_qtdb(rec_id):
    rec = wfdb.rdrecord(f"qtdb/{rec_id}")
    ann = wfdb.rdann(f"qtdb/{rec_id}", "pu")

    signal = rec.p_signal[:, 0].astype(float)
    fs = rec.fs

    beats = [int(s) for s, sym in zip(ann.sample, ann.symbol)
             if sym in QTDB_BEAT_SYMBOLS]
    return signal, fs, np.array(beats, dtype=int)


# -------------------------------------------------------
# Evaluación
# -------------------------------------------------------
def eval_detector(peaks_pred, peaks_true, tol_ms, fs):
    tol_samp = int(round(tol_ms * fs / 1000.0))
    TP = 0
    FP = 0
    used = np.zeros(len(peaks_true), dtype=bool)

    for p in peaks_pred:
        if len(peaks_true) == 0:
            FP += 1
            continue

        diffs = np.abs(peaks_true - p)
        idx = np.argmin(diffs)

        if diffs[idx] <= tol_samp:
            if not used[idx]:
                TP += 1
                used[idx] = True
            else:
                FP += 1
        else:
            FP += 1

    FN = np.sum(~used)
    Se = TP / (TP + FN + 1e-12)
    PP = TP / (TP + FP + 1e-12)
    F1 = 2 * Se * PP / (Se + PP + 1e-12)
    return TP, FP, FN, Se, PP, F1


# -------------------------------------------------------
# Erpintos V2 con threshold variable
# -------------------------------------------------------
def erpintos_v2(ecg, fs, thr):
    peaks_mmd, env_mmd = run_mmdlite(ecg, fs)
    peaks_dmac, env_dmac, sqi = safe_run_dmacslite(ecg, fs)
    peaks_nk = detect_r_peaks_neurokitlite(ecg, fs)
    peaks_gb = detect_r_peaks_gilbertlite(ecg, fs)
    peaks_ch = detect_r_peaks_christovlite(ecg, fs)

    candidates = np.unique(np.concatenate([
        peaks_mmd, peaks_dmac, peaks_nk, peaks_gb, peaks_ch
    ]))

    feats = build_features_for_record(
        record_id="X",
        fs=fs,
        signal=ecg,
        ann_beats=peaks_nk,             # RR aprox
        candidate_indices=candidates,
        peaks_mmd=peaks_mmd,
        env_mmd=env_mmd,
        peaks_dmac=peaks_dmac,
        env_dmac=env_dmac,
        peaks_neurokit=peaks_nk,
        peaks_gilbert=peaks_gb,
        peaks_christov=peaks_ch,
        sqi_array=sqi,
    )

    X = feats[FEATURE_COLS_V2].fillna(0).values
    probs = MODEL_V2.predict_proba(X)[:, 1]
    pred = (probs >= thr).astype(int)
    return candidates[pred == 1]


# -------------------------------------------------------
# Main
# -------------------------------------------------------
def main():

    # detectar todos los registros QTDB
    files = os.listdir("qtdb")
    recs = sorted({f.split(".")[0] for f in files if f.startswith("sel")})

    print("Registros QTDB encontrados:", recs)

    # thresholds a probar
    thresholds = np.linspace(0.30, 0.90, 25)

    best_thr = None
    best_f1 = -1

    print("\n================= BARRIDO QTDB =================")
    for thr in thresholds:
        total_TP = total_FP = total_FN = 0

        for rec_id in recs:
            ecg, fs, r_true = load_qtdb(rec_id)
            pred = erpintos_v2(ecg, fs, thr)
            TP, FP, FN, _, _, _ = eval_detector(pred, r_true, 80, fs)

            total_TP += TP
            total_FP += FP
            total_FN += FN

        Se = total_TP / (total_TP + total_FN + 1e-12)
        PP = total_TP / (total_TP + total_FP + 1e-12)
        F1 = 2 * Se * PP / (Se + PP + 1e-12)

        print(f"thr={thr:.3f}  Se={Se*100:.2f}%  +P={PP*100:.2f}%  F1={F1*100:.2f}%")

        if F1 > best_f1:
            best_f1 = F1
            best_thr = thr

    print("\n=============== RESULTADO FINAL ===============")
    print(f"Mejor threshold para QTDB = {best_thr:.3f}")
    print(f"Mejor F1 = {best_f1*100:.2f}%")

if __name__ == "__main__":
    main()