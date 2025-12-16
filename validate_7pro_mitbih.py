"""
Valida los 7 detectores PRO (Neurokit, Hamilton, PanTompkins, Christov,
Elgendi, Engzee, GQRS) en TODOS los registros MIT-BIH que tenemos.

Usa:
  - Señales en ./mitbih
  - Anotador 'atr' como verdad (latidos: N,L,R,V,/,A,a,J,e,E,F)
"""

import numpy as np
import wfdb

from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)

# ---------------------------------------------------------
# Lista de registros MIT-BIH (los 48 clásicos)
# ---------------------------------------------------------
MITBIH_RECORDS = [
    "100","101","102","103","104","105","106","107","108","109",
    "111","112","113","114","115","116","117","118",
    "119","121","122","123","124","200","201","202","203","205",
    "207","208","209","210","212","213","214","215","217","219",
    "220","221","222","223","228","230","231","232","233","234"
]

# símbolos que consideramos “latido” en MIT-BIH
MITBIH_BEAT_SYMBOLS = ["N","L","R","V","/","A","a","J","e","E","F"]


# ---------------------------------------------------------
# Carga MIT-BIH
# ---------------------------------------------------------
def load_mitbih(rec_id: str):
    """
    Carga señal + anotaciones de MIT-BIH desde ./mitbih usando anotador 'atr'.
    """
    base = f"mitbih/{rec_id}"
    rec = wfdb.rdrecord(base)
    ann = wfdb.rdann(base, "atr")

    signal = rec.p_signal[:, 0].astype(float)
    fs = rec.fs

    beats = [
        int(s) for s, sym in zip(ann.sample, ann.symbol)
        if sym in MITBIH_BEAT_SYMBOLS
    ]
    return signal, fs, np.array(beats, dtype=int)


# ---------------------------------------------------------
# Métricas
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():
    print("=== Validación 7 PRO en MIT-BIH (48 registros) ===")

    global_summary = {
        "Neurokit":    [0, 0, 0],
        "Hamilton":    [0, 0, 0],
        "PanTompkins":[0, 0, 0],
        "Christov":    [0, 0, 0],
        "Elgendi":     [0, 0, 0],
        "Engzee":      [0, 0, 0],
        "GQRS":        [0, 0, 0],
    }

    for rec_id in MITBIH_RECORDS:
        print(f"\n>> {rec_id}")
        ecg, fs, r_true = load_mitbih(rec_id)

        dets = {
            "Neurokit":    detect_r_peaks_neurokit_pro(ecg, fs),
            "Hamilton":    detect_r_peaks_hamilton_pro(ecg, fs),
            "PanTompkins": detect_r_peaks_pantompkins_pro(ecg, fs),
            "Christov":    detect_r_peaks_christov_pro(ecg, fs),
            "Elgendi":     detect_r_peaks_elgendi_pro(ecg, fs),
            "Engzee":      detect_r_peaks_engzee_pro(ecg, fs),
            "GQRS":        detect_r_peaks_gqrs_pro(ecg, fs),
        }

        for name, peaks in dets.items():
            TP, FP, FN, Se, PP, F1 = eval_detector(peaks, r_true, tol_ms=80, fs=fs)
            global_summary[name][0] += TP
            global_summary[name][1] += FP
            global_summary[name][2] += FN

            print(
                f"  {name:<11} Se={Se*100:5.2f}%  PP={PP*100:5.2f}%  F1={F1*100:5.3f}"
            )

    print("\n=== GLOBAL ===")
    for name, (TP, FP, FN) in global_summary.items():
        Se = TP / (TP + FN + 1e-12)
        PP = TP / (TP + FP + 1e-12)
        F1 = 2 * Se * PP / (Se + PP + 1e-12)
        print(
            f"{name:<11} Se={Se*100:5.2f}%  PP={PP*100:5.2f}%  F1={F1*100:5.3f}"
        )


if __name__ == "__main__":
    main()