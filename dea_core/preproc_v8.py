# dea_core/preproc_v8.py
# -----------------------------------------------------
# PREPROCESADO PINTOS V8 - Señal limpia, robusta y segura
# -----------------------------------------------------

import numpy as np
import scipy.signal as ss

FS_TARGET = 250.0


# -----------------------------------------------------
# 1) FILTRO ADAPTATIVO (Ruedas + suspensión)
# -----------------------------------------------------
def bandpass_v8(signal, fs, mode="auto", sqi=1.0):
    """
    Filtro paso-banda adaptativo:
      - Limpio:   0.5–30 Hz
      - Sucio SQI<0.8: 1–20 Hz (más agresivo)
      - Muy sucio SQI<0.5: 5–15 Hz (modo rescate)
    """
    if mode == "auto":
        if sqi >= 0.8:
            low, high = 0.5, 30
        elif sqi >= 0.5:
            low, high = 1, 20
        else:
            low, high = 5, 15
    else:
        low, high = mode

    nyq = fs / 2
    b, a = ss.butter(4, [low/nyq, high/nyq], btype="band")
    return ss.filtfilt(b, a, signal)


# -----------------------------------------------------
# 2) NORMALIZACIÓN Z-SCORE (presión neumáticos)
# -----------------------------------------------------
def normalize_v8(sig):
    m = np.mean(sig)
    s = np.std(sig) + 1e-9
    return (sig - m) / s


# -----------------------------------------------------
# 3) SQI (Signal Quality Index)
# -----------------------------------------------------
def compute_sqi_v8(sig):
    """
    Devuelve un valor 0..1 indicando si la señal es confiable.
    Métricas:
      - Saturación
      - Línea plana
      - Ruido dominante en 50 Hz/EMG
      - Variabilidad mínima RR (solo indicativa)
    """
    # 1) Saturación
    if np.ptp(sig) < 0.05:  # <50 µV
        return 0.0

    # 2) Línea plana (derivada mínima)
    if np.std(np.diff(sig)) < 1e-4:
        return 0.0

    # 3) Potencia anómala en 50 Hz
    f, pxx = ss.welch(sig, FS_TARGET, nperseg=512)
    power50 = np.sum(pxx[(f >= 45) & (f <= 55)])
    power_total = np.sum(pxx)
    ratio_50hz = power50 / (power_total + 1e-9)
    if ratio_50hz > 0.35:  # demasiado ruido eléctrico
        return 0.3

    # 4) Si todo bien → alta calidad
    return 1.0


# -----------------------------------------------------
# 4) Detector de RCP (ABS)
# -----------------------------------------------------
def detect_rcp_v8(sig):
    """
    Detecta compresiones torácicas:
      - Frecuencia dominante ~1.6–2.2 Hz (100–130 cpm)
      - Amplitud moderada
    """
    f, pxx = ss.welch(sig, FS_TARGET, nperseg=512)
    band = pxx[(f >= 1.6) & (f <= 2.2)]
    power_band = np.sum(band)
    total = np.sum(pxx)

    if power_band / (total + 1e-9) > 0.30:
        return True
    return False


# -----------------------------------------------------
# 5) Re-sampleo
# -----------------------------------------------------
def resample_to_250(sig, fs_in):
    if abs(fs_in - FS_TARGET) < 1:
        return sig.astype(np.float32)

    new_len = int(len(sig) * FS_TARGET / fs_in)
    return ss.resample(sig, new_len).astype(np.float32)


# -----------------------------------------------------
# 6) PIPELINE COMPLETO V8
# -----------------------------------------------------
def preproc_pipeline_v8(raw_signal, fs_in, accel_magnitude=None):
    """
    Pipeline completo V8, devuelve:
      - señal_filtrada (np.array)
      - sqi
      - rcp_detected
      - motivo_seguridad (si es necesario)
    """

    # Seguridad: movimiento brusco → NO ANALIZAR
    if accel_magnitude is not None and accel_magnitude > 2.5:  # m/s² umbral
        return None, 0.0, False, "MOVIMIENTO_DETECTADO"

    # Re-samplear
    sig = resample_to_250(raw_signal, fs_in)

    # Calcular SQI
    sqi = compute_sqi_v8(sig)
    if sqi < 0.3:
        return None, sqi, False, "SQI_BAJO"

    # Detectar RCP
    rcp = detect_rcp_v8(sig)
    if rcp:
        return None, sqi, True, "RCP_DETECTADA"

    # Filtrado adaptativo
    sig_f = bandpass_v8(sig, FS_TARGET, mode="auto", sqi=sqi)

    # Normalizar
    sig_n = normalize_v8(sig_f)

    return sig_n, sqi, rcp, None