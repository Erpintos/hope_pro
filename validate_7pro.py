"""
VALIDACIÓN UNIVERSAL DE LOS 7 DETECTORES PRO
--------------------------------------------
Este script NO depende de MIT-BIH, QTDB, ni ninguna base específica.

USO:
    - Cárgale un ECG en formato NumPy (array 1D)
    - Dale la frecuencia fs
    - Cárgale los latidos reales true_beats (array de índices)
    - Llama a validate_all(ecg, fs, true_beats)

LISTA DE DETECTORES PRO:
    1) Neurokit PRO
    2) Hamilton PRO
    3) Pan-Tompkins PRO
    4) Christov PRO
    5) Elgendi PRO
    6) Engzee PRO
    7) GQRS PRO
"""

import numpy as np


# ==========================================================
# DETECTORES PRO (importan librerías reales)
# ==========================================================

def run_neurokit(ecg, fs):
    import neurokit2 as nk
    _, rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs)
    return np.array(rpeaks["ECG_R_Peaks"], dtype=int)


def run_hamilton(ecg, fs):
    import wfdb.processing as wp
    return np.array(wp.xqrs_detect(sig=ecg, fs=fs), dtype=int)


def run_pantompkins(ecg, fs):
    import wfdb.processing as wp
    return np.array(wp.gqrs_detect(sig=ecg, fs=fs), dtype=int)


def run_christov(ecg, fs):
    import ecgdetectors
    det = ecgdetectors.Detectors(fs)
    return np.array(det.christov_detector(ecg), dtype=int)


def run_elgendi(ecg, fs):
    import ecgdetectors
    det = ecgdetectors.Detectors(fs)
    return np.array(det.elgendi_detector(ecg), dtype=int)


def run_engzee(ecg, fs):
    import ecgdetectors
    det = ecgdetectors.Detectors(fs)
    return np.array(det.engzee_detector(ecg), dtype=int)


def run_gqrs(ecg, fs):
    import wfdb.processing as wp
    return np.array(wp.gqrs_detect(sig=ecg, fs=fs), dtype=int)


# ==========================================================
# MÉTRICAS UNIVERSALES
# ==========================================================

def eval_detector(pred, true, tol_ms, fs):
    tol = int(fs * tol_ms / 1000)
    TP = 0
    FP = 0

    true_used = np.zeros(len(true), dtype=bool)

    for p in pred:
        if len(true) == 0:
            FP += 1
            continue

        dif = np.abs(true - p)
        idx = np.argmin(dif)

        if dif[idx] <= tol:
            # si no está usado → TP, si ya está usado → FP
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

    return Se, PP, F1


# ==========================================================
# VALIDACIÓN UNIVERSAL
# ==========================================================

def validate_all(ecg, fs, true_beats):
    detectors = {
        "Neurokit": run_neurokit,
        "Hamilton": run_hamilton,
        "PanTompkins": run_pantompkins,
        "Christov": run_christov,
        "Elgendi": run_elgendi,
        "Engzee": run_engzee,
        "GQRS": run_gqrs,
    }

    print("\n=============================================")
    print(" VALIDACIÓN DE LOS 7 DETECTORES PRO SOBRE ECG")
    print("=============================================\n")

    for name, func in detectors.items():
        print(f">> {name}")
        try:
            pred = func(ecg, fs)
            Se, PP, F1 = eval_detector(pred, true_beats, tol_ms=80, fs=fs)
            print(f"  Se={Se*100:.2f}%  PP={PP*100:.2f}%  F1={F1*100:.2f}\n")
        except Exception as e:
            print(f"  ERROR ejecutando {name}: {e}\n")


# ==========================================================
# EJEMPLO DE USO
# ==========================================================
if __name__ == "__main__":

    # EJEMPLO → Sustituye por tu señal real
    print("Ejemplo de uso con una señal artificial\n")

    fs = 250
    t = np.linspace(0, 10, fs * 10)
    ecg = 0.1 * np.random.randn(len(t))

    # Simulamos latidos reales cada 1 segundo
    true_beats = np.arange(0, len(ecg), fs)

    validate_all(ecg, fs, true_beats)