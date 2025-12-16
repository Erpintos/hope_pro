"""
Definición de los 7 detectores PRO:
1. NeuroKit PRO
2. Hamilton PRO
3. Pan–Tompkins PRO
4. Christov PRO
5. Elgendi PRO
6. Engzee PRO
7. GQRS PRO

Este archivo NO toca nada de Erpintos ni del sistema de franquicia.
Solo define a los jugadores PRO originales para pruebas limpias.
"""

import wfdb
import neurokit2 as nk
import numpy as np

# ==========================================================
# 1. NeuroKit PRO
# ==========================================================
def detect_r_peaks_neurokit_pro(ecg, fs):
    try:
        _, rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs)
        return np.array(rpeaks["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 2. Hamilton PRO
# ==========================================================
def detect_r_peaks_hamilton_pro(ecg, fs):
    try:
        rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs, method="hamilton")
        return np.array(rpeaks[1]["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 3. Pan–Tompkins PRO
# ==========================================================
def detect_r_peaks_pantompkins_pro(ecg, fs):
    try:
        rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs, method="pantompkins1985")
        return np.array(rpeaks[1]["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 4. Christov PRO
# ==========================================================
def detect_r_peaks_christov_pro(ecg, fs):
    try:
        rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs, method="christov")
        return np.array(rpeaks[1]["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 5. Elgendi PRO
# ==========================================================
def detect_r_peaks_elgendi_pro(ecg, fs):
    try:
        rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs, method="elgendi")
        return np.array(rpeaks[1]["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 6. Engzee PRO
# ==========================================================
def detect_r_peaks_engzee_pro(ecg, fs):
    try:
        rpeaks = nk.ecg_peaks(ecg, sampling_rate=fs, method="engzee")
        return np.array(rpeaks[1]["ECG_R_Peaks"], dtype=int)
    except Exception:
        return np.array([], dtype=int)

# ==========================================================
# 7. GQRS PRO (WFDB)
# ==========================================================
def detect_r_peaks_gqrs_pro(ecg, fs):
    """
    GQRS requiere WFDB. Detecta con el algoritmo pro de Harvard.
    """
    try:
        # Crear un record temporal en memoria
        wfdb.wrsamp("tmp_ecg",
                    fs=fs,
                    units=["mV"],
                    sig_name=["ECG"],
                    p_signal=np.array(ecg).reshape(-1, 1))

        rpeaks = wfdb.processing.gqrs_detect(sig=ecg, fs=fs)

        return np.array(rpeaks, dtype=int)
    except Exception:
        return np.array([], dtype=int)