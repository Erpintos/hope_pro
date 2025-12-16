import os
import wfdb
import numpy as np

# ==========================================================
# Importar jugadores LITE y PRO
# ==========================================================

# --- LITE (Hope original) ---
from detector_lite_5players import (
    detect_r_peaks_hamiltonlite,
    detect_r_peaks_neurokitlite,
    detect_r_peaks_christovlite,
    detect_r_peaks_gilbertlite,
)
from mmd_aamt_lite import run_mmdlite
from dmacs_sqi_lite import run_dmacslite

# --- PRO (Hope Pro) ---
from player_7pro import (
    detect_r_peaks_neurokit_pro    as detect_neurokit_pro,
    detect_r_peaks_hamilton_pro    as detect_hamilton_pro,
    detect_r_peaks_pantompkins_pro as detect_pantompkins_pro,
    detect_r_peaks_christov_pro    as detect_christov_pro,
    detect_r_peaks_elgendi_pro     as detect_elgendi_pro,
    detect_r_peaks_engzee_pro      as detect_engzee_pro,
    detect_r_peaks_gqrs_pro        as detect_gqrs_pro,
)

# ==========================================================
# EVALUACIÓN
# ==========================================================
def eval_detector(pred, truth, fs, tol_ms=80):
    tol = int(round(tol_ms * fs / 1000.0))
    TP = 0
    FP = 0
    truth_used = np.zeros(len(truth), dtype=bool)

    for p in pred:
        if len(truth) == 0:
            FP += 1
            continue
        diffs = np.abs(truth - p)
        idx = np.argmin(diffs)
        if diffs[idx] <= tol:
            if not truth_used[idx]:
                TP += 1
                truth_used[idx] = True
            else:
                FP += 1
        else:
            FP += 1

    FN = np.sum(~truth_used)

    Se = TP / (TP + FN + 1e-12)
    PP = TP / (TP + FP + 1e-12)
    F1 = 2 * Se * PP / (Se + PP + 1e-12)
    return TP, FP, FN, Se, PP, F1


# ==========================================================
# RUN VALIDATION UNIVERSAL
# ==========================================================
def run_validation(base_path, records, mode="pro"):
    """
    base_path: carpeta donde está la base descargada (ej: data/mitbih)
    records: lista de IDs (ej: ["100","101",...])
    mode: "pro" o "lite"
    """

    print("=====================================")
    print(f" VALIDACIÓN EN {base_path}  [{mode.upper()}]")
    print("=====================================")

    global_stats = {
        "TP": 0,
        "FP": 0,
        "FN": 0,
    }

    for rec in records:
        print(f"\n>> {rec}")

        # --------------------------------------------------
        # CARGA DE SEÑAL + ANOTACIONES
        # --------------------------------------------------
        try:
            record = wfdb.rdrecord(os.path.join(base_path, rec))
            ann = wfdb.rdann(os.path.join(base_path, rec), "atr")
        except:
            print(f"  ⚠️ No se pudo cargar {rec}")
            continue

        ecg = record.p_signal[:, 0]
        fs = record.fs
        truth = ann.sample

        # --------------------------------------------------
        # SELECCIÓN DEL MODELO
        # --------------------------------------------------
        if mode == "pro":
            detectors = {
                "Neurokit":     detect_neurokit_pro(ecg, fs),
                "Hamilton":     detect_hamilton_pro(ecg, fs),
                "PanTompkins":  detect_pantompkins_pro(ecg, fs),
                "Christov":     detect_christov_pro(ecg, fs),
                "Elgendi":      detect_elgendi_pro(ecg, fs),
                "Engzee":       detect_engzee_pro(ecg, fs),
                "GQRS":         detect_gqrs_pro(ecg, fs),
            }
        else:  # LITE
            peaks_mmd, _ = run_mmdlite(ecg, fs)
            peaks_dmac, _, _ = run_dmacslite(ecg, fs)

            detectors = {
                "Neurokit": detect_r_peaks_neurokitlite(ecg, fs),
                "Hamilton": detect_r_peaks_hamiltonlite(ecg, fs),
                "Christov": detect_r_peaks_christovlite(ecg, fs),
                "Gilbert":  detect_r_peaks_gilbertlite(ecg, fs),
                "MMD":      peaks_mmd,
                "SQI":      peaks_dmac,
            }

        # --------------------------------------------------
        # EVALUAR DETECTORES
        # --------------------------------------------------
        for name, pred in detectors.items():
            TP, FP, FN, Se, PP, F1 = eval_detector(pred, truth, fs)
            print(
                f"  {name:12}  Se={Se*100:5.2f}%  PP={PP*100:5.2f}%  F1={F1*100:6.3f}"
            )

            global_stats["TP"] += TP
            global_stats["FP"] += FP
            global_stats["FN"] += FN

    # --------------------------------------------------
    # RESUMEN GLOBAL
    # --------------------------------------------------
    TP = global_stats["TP"]
    FP = global_stats["FP"]
    FN = global_stats["FN"]

    Se = TP / (TP + FN + 1e-12)
    PP = TP / (TP + FP + 1e-12)
    F1 = 2 * Se * PP / (Se + PP + 1e-12)

    print("\n===== GLOBAL =====")
    print(f"Sensitivity:  {Se*100:.2f}%")
    print(f"Precision:    {PP*100:.2f}%")
    print(f"F1 Score:     {F1*100:.3f}%")
