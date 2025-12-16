"""
Valida los top 6 detectores (Hamilton, Neurokit, Christov, Gilbert, MMD, SQI)
+ Erpintos V2 usando QTDB.

Erpintos V2 usa el modelo entrenado desde el CSV:
    erpintos_v2_rf_from_csv.joblib
"""

import os
import numpy as np
import wfdb
import joblib

from detector_lite_5players import (
    detect_r_peaks_hamiltonlite,
    detect_r_peaks_neurokitlite,
    detect_r_peaks_christovlite,
    detect_r_peaks_gilbertlite,
)
from mmd_aamt_lite import run_mmdlite
from dmacs_sqi_lite import run_dmacslite
from erpintos_features import build_features_for_record

# ==========================================================
# Cargar modelo Erpintos V2
# ==========================================================
MODEL_PATH_V2 = "erpintos_v2_rf_from_csv.joblib"

print(f"Cargando modelo Erpintos V2 desde {MODEL_PATH_V2} ...")
DATA_V2 = joblib.load(MODEL_PATH_V2)
MODEL_V2 = DATA_V2["model"]
FEATURE_COLS_V2 = DATA_V2["feature_cols"]
THR_OPT_V2 = DATA_V2["thr_opt"]


# ==========================================================
# Wrapper SEGURO para DMACS (igual que en build_erpintos_database_v2)
# ==========================================================
def safe_run_dmacslite(ecg: np.ndarray, fs: float):
    """
    Intenta ejecutar run_dmacslite. Soporta:
      - versiones que devuelven (peaks, env, sqi)
      - versiones que devuelven (peaks, env)
    Y si DMACS peta (filtfilt, etc.), devuelve un fallback seguro:
      - peaks vacíos
      - env = 0
      - sqi = 1
    """
    try:
        try:
            # Intento "nuevo" (3 salidas)
            peaks_dmac, env_dmac, sqi = run_dmacslite(ecg, fs)
        except ValueError:
            # Versión "vieja" (2 salidas)
            peaks_dmac, env_dmac = run_dmacslite(ecg, fs)
            sqi = np.ones_like(ecg, dtype=float)
        return peaks_dmac, env_dmac, sqi

    except Exception as e:
        print(f"⚠️  DMACS falló en validate_top6_qtdb: {e}. Usando fallback (env=0, sqi=1)")
        peaks_dmac = np.array([], dtype=int)
        env_dmac = np.zeros_like(ecg, dtype=float)
        sqi = np.ones_like(ecg, dtype=float)
        return peaks_dmac, env_dmac, sqi


# ==========================================================
# Función para ejecutar Erpintos V2 en un registro
# ==========================================================
def detect_r_peaks_erpintos_v2(ecg: np.ndarray, fs: float, thr_qtdb: float | None = None):
    """
    Aplica Erpintos V2:
      - Genera candidatos con MMD, DMACS, Neurokit, Gilbert, Christov.
      - Construye las mismas features que en el CSV.
      - Pasa por el RandomForest de Erpintos V2.
      - Aplica umbral thr_qtdb (si es None, usa THR_OPT_V2).
      - Devuelve los índices de los picos aceptados.
    """
    # --- Detectores base para candidatos ---
    peaks_mmd, env_mmd = run_mmdlite(ecg, fs)
    peaks_dmac, env_dmac, sqi = safe_run_dmacslite(ecg, fs)

    peaks_nk = detect_r_peaks_neurokitlite(ecg, fs)
    peaks_gb = detect_r_peaks_gilbertlite(ecg, fs)
    peaks_ch = detect_r_peaks_christovlite(ecg, fs)

    # Unión de todos los picos candidatos
    candidates = np.unique(
        np.concatenate([
            peaks_mmd,
            peaks_dmac,
            peaks_nk,
            peaks_gb,
            peaks_ch
        ])
    )

    # Usamos Neurokit como proxy de anotaciones para RR features
    ann_approx = peaks_nk.copy()

    feats = build_features_for_record(
        record_id="qtdb",
        fs=fs,
        signal=ecg,
        ann_beats=ann_approx,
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

    # Alinear columnas con las del entrenamiento
    X = feats[FEATURE_COLS_V2].fillna(0.0).values

    probs = MODEL_V2.predict_proba(X)[:, 1]
    thr = THR_OPT_V2 if (thr_qtdb is None) else float(thr_qtdb)
    pred = (probs >= thr).astype(int)

    return candidates[pred == 1]


# ==========================================================
# Carga anotaciones QTDB
# ==========================================================
QTDB_BEAT_SYMBOLS = ['N', 'L', 'R', '/', 'A', 'a', 'J', 'e']

def load_qtdb(rec_id: str):
    """
    Carga QTDB desde ./qtdb usando anotador 'pu'
    (coincide con build_erpintos_database_v2.py).
    """
    base = f"qtdb/{rec_id}"
    rec = wfdb.rdrecord(base)
    ann = wfdb.rdann(base, "pu")

    signal = rec.p_signal[:, 0].astype(float)
    fs = rec.fs

    beats = [
        int(s) for s, sym in zip(ann.sample, ann.symbol)
        if sym in QTDB_BEAT_SYMBOLS
    ]
    return signal, fs, np.array(beats, dtype=int)


# ==========================================================
# Evaluación métrica
# ==========================================================
def eval_detector(peaks_pred, peaks_true, tol_ms, fs):
    tol_samp = int(round(tol_ms * fs / 1000.0))
    TP = 0
    FP = 0

    true_used = np.zeros(len(peaks_true), dtype=bool)

    for p in peaks_pred:
        if len(peaks_true) == 0:
            FP += 1
            continue

        diffs = np.abs(peaks_true - p)
        idx = np.argmin(diffs)
        if diffs[idx] <= tol_samp:
            if not true_used[idx]:
                TP += 1
                true_used[idx] = True
            else:
                FP += 1
        else:
            FP += 1

    FN = np.sum(~true_used)

    Se = TP / (TP + FN + 1e-12)
    PP = TP / (TP + FP + 1e-12)
    F1 = 2 * Se * PP / (Se + PP + 1e-12)

    return TP, FP, FN, Se, PP, F1


# ==========================================================
# Descubrir todos los registros sel* en ./qtdb
# ==========================================================
def discover_qtdb_records():
    """
    Devuelve todos los registros de QTDB tipo 'sel*' que haya en ./qtdb
    (por ejemplo sel100, sel102, sel123, sel302, etc.).
    """
    files = os.listdir("qtdb")
    recs = set()
    for f in files:
        if f.startswith("sel"):
            recs.add(f.split(".")[0])
    return sorted(recs)


QTDB_LIST = discover_qtdb_records()


# ==========================================================
# MAIN
# ==========================================================
def main():
    print("=============== QTDB → TOP 6 + Erpintos V2 ===============")

    global_summary = {
        "Hamilton":   [0, 0, 0],
        "Neurokit":   [0, 0, 0],
        "Christov":   [0, 0, 0],
        "Gilbert":    [0, 0, 0],
        "MMD":        [0, 0, 0],
        "SQI":        [0, 0, 0],
        "ErpintosV2": [0, 0, 0],
    }

    # Umbral específico para QTDB
    thr_qtdb = 0.65

    for rec_id in QTDB_LIST:
        print(f"\n>>> Evaluando {rec_id}")
        ecg, fs, r_true = load_qtdb(rec_id)

        # Top 6 clásicos
        dets = {
            "Hamilton": detect_r_peaks_hamiltonlite(ecg, fs),
            "Neurokit": detect_r_peaks_neurokitlite(ecg, fs),
            "Christov": detect_r_peaks_christovlite(ecg, fs),
            "Gilbert":  detect_r_peaks_gilbertlite(ecg, fs),
        }

        peaks_mmd, _ = run_mmdlite(ecg, fs)
        dets["MMD"] = peaks_mmd

        peaks_dmac, env_dmac, sqi = safe_run_dmacslite(ecg, fs)
        dets["SQI"] = peaks_dmac

        # Erpintos V2
        print(f"Cargando Erpintos V2 (thr_qtdb={thr_qtdb:.2f})...")
        dets["ErpintosV2"] = detect_r_peaks_erpintos_v2(ecg, fs, thr_qtdb)

        # Métricas por detector
        for name, pred in dets.items():
            TP, FP, FN, Se, PP, F1 = eval_detector(pred, r_true, 80, fs)
            global_summary[name][0] += TP
            global_summary[name][1] += FP
            global_summary[name][2] += FN

            print(
                f"  [{name}] TP={TP}, FP={FP}, FN={FN}  "
                f"-> Se={Se*100:.2f}%, +P={PP*100:.2f}%, F1={F1*100:.3f}"
            )

    print("\n==================== RESUMEN GLOBAL ====================")
    for name, (TP, FP, FN) in global_summary.items():
        Se = TP / (TP + FN + 1e-12)
        PP = TP / (TP + FP + 1e-12)
        F1 = 2 * Se * PP / (Se + PP + 1e-12)
        print(
            f"[{name}] TP={TP}, FP={FP}, FN={FN} "
            f"-> Se={Se*100:.2f}%, +P={PP*100:.2f}%, F1={F1*100:.3f}"
        )


if __name__ == "__main__":
    main()