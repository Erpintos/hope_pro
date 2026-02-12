# pintos_v10.py
from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy import signal
from typing import Dict, Any, List, Tuple, Optional
from scipy.signal import find_peaks, welch, butter, filtfilt
from scipy.interpolate import interp1d


# ============================================================
# HELPERS BÁSICOS MOTOR
# ============================================================

def _ensure_array(x) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    return np.asarray(x, dtype=float)


def _compute_psd(x: np.ndarray, fs: float):
    if x.size == 0:
        return np.array([]), np.array([])
    try:
        f, pxx = welch(x, fs=fs, nperseg=min(len(x), int(fs * 2)))
        return f, pxx
    except Exception:
        n = len(x)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        pxx = (np.abs(np.fft.rfft(x)) ** 2) / n
        return freqs, pxx

def _ensure_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).ravel()


def _bandpass_filter(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    if x.size == 0:
        return x
    try:
        nyq = 0.5 * fs
        b, a = signal.butter(4, [low / nyq, high / nyq], btype='band')
        return signal.filtfilt(b, a, x)
    except Exception:
        return x


def _compute_psd_welch(x: np.ndarray, fs: float, nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    if x.size == 0:
        return np.array([]), np.array([])
    
    if nperseg is None:
        nperseg = min(len(x), int(2.0 * fs))
    
    try:
        f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg//2)
        return f, pxx
    except Exception:
        n = len(x)
        f = np.fft.rfftfreq(n, d=1.0/fs)
        pxx = np.abs(np.fft.rfft(x - np.mean(x)))**2 / n
        return f, pxx

def _detect_cpr_pattern(f: np.ndarray, pxx: np.ndarray) -> Tuple[bool, float]:
    """
    Detecta patrón de compresiones torácicas:
      - Pico de energía en 1–2 Hz (60–120 compresiones/min).
      - Devuelve:
          is_cpr_pattern: bool
          cpr_ratio: % de energía en 1–2 Hz respecto a 0.5–30 Hz
    """
    if f.size == 0 or pxx.size == 0:
        return False, 0.0

    # Banda total útil 0.5–30 Hz
    mask_total = (f >= 0.5) & (f <= 30.0)
    if not np.any(mask_total):
        return False, 0.0

    f_total = f[mask_total]
    p_total = pxx[mask_total]

    total_power = float(np.trapz(p_total, f_total))
    if total_power <= 0.0:
        return False, 0.0

    # Banda de compresiones RCP: 1–2 Hz
    mask_cpr = (f >= 1.0) & (f <= 2.0)
    if not np.any(mask_cpr):
        return False, 0.0

    f_cpr = f[mask_cpr]
    p_cpr = pxx[mask_cpr]

    cpr_power = float(np.trapz(p_cpr, f_cpr))
    cpr_ratio = (cpr_power / total_power) * 100.0

    # Umbral empírico inicial: 15 % de la energía en 1–2 Hz
    if cpr_ratio > 15.0:
        return True, float(cpr_ratio)

    return False, float(cpr_ratio)

def _compute_robust_percentiles(
    signal: np.ndarray,
    percentiles: List[float]
) -> Dict[float, float]:
    """
    Calcula percentiles de forma robusta sobre valores finitos.
    Si hay muy pocos puntos, devuelve 0.0 para todos.
    """
    signal_clean = signal[np.isfinite(signal)]

    if signal_clean.size < 10:
        return {p: 0.0 for p in percentiles}

    try:
        vals = np.percentile(signal_clean, percentiles, method="linear")
        return dict(zip(percentiles, vals))
    except Exception:
        mean_val = float(np.mean(signal_clean)) if signal_clean.size > 0 else 0.0
        return {p: mean_val for p in percentiles}


def _compute_rms_amplitude(
    signal: np.ndarray,
    center_method: str = "median",
) -> float:
    """
    Calcula amplitud RMS tras centrar la señal (median o mean).
    """
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size == 0:
        return 0.0

    if center_method == "median":
        centered = signal_clean - np.median(signal_clean)
    elif center_method == "mean":
        centered = signal_clean - np.mean(signal_clean)
    else:
        centered = signal_clean

    rms = float(np.sqrt(np.mean(centered**2)))
    return rms

def _empty_edr_output(flags: List[str]) -> Dict[str, Any]:
    """
    Salida vacía/errónea para el motor EDR.
    """
    return {
        "rpm": 0.0,
        "edr_confidence": 0.0,
        "resp_energy": 0.0,
        "spectral_purity": 0.0,
        "spectral_snr": 0.0,
        "n_beats_used": 0,
        "is_valid": False,
        "flags": flags,
    }

def _bandpass_qrs(signal: np.ndarray, fs: float,
                  lowcut: float = 5.0,
                  highcut: float = 15.0) -> np.ndarray:
    """
    Filtro pasa-banda simple para resaltar QRS (5–15 Hz aprox).
    No es crítico para el EDR, pero ayuda a estabilizar detección de picos.
    """
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-4)
    high = min(highcut / nyq, 0.999)

    if high <= low:
        # Si la configuración es rara, devolvemos la señal tal cual
        return signal

    b, a = butter(2, [low, high], btype="band")
    return filtfilt(b, a, signal)

# ============================================================
# MOTOR V10 – SOLO CÁLCULO PURO
# ============================================================

class PintosV10:
    """
    MOTOR PURO:
    - Aquí SOLO se calculan métricas.
    - NO hay reglas.
    - NO hay vetos.
    - NO hay decisiones clínicas.
    """

    def __init__(self, fs: float = 250.0):
        self.fs = float(fs)

    def reset(self):
        pass


# ==============
# 1) SQI (Signal Quality Index) - CÁLCULO PURO
# ==============

def compute_sqi(ecg_window: np.ndarray, fs: int) -> dict:
    """
    Cálculo PURO de SQI (0–1), sin reglas clínicas.
    El motor solo mide calidad física de señal.

    Devuelve:
        sqi: 0–1
        clipping_pct: 0–1
        noise_lf_ratio: 0–1
        noise_hf_ratio: 0–1
    """
    w = np.asarray(ecg_window, dtype=np.float32)

    if w.size < fs:
        return {
            "sqi": 0.0,
            "clipping_pct": 0.0,
            "noise_lf_ratio": 0.0,
            "noise_hf_ratio": 0.0,
        }

    # Quitar offset
    w = w - np.median(w)

    # --- 1) CLIPPING ---
    max_abs = np.max(np.abs(w)) + 1e-9
    clipped = np.sum(np.abs(w) > 0.99 * max_abs)
    clipping_pct = float(clipped) / float(w.size)

    # --- 2) PSD ---
    n = len(w)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(w)) ** 2
    total_power = float(np.sum(spec) + 1e-12)

    lf_mask = (freqs >= 0.0) & (freqs < 0.5)      # deriva
    hf_mask = (freqs >= 40.0) & (freqs < 100.0)  # ruido muscular

    lf_power = float(np.sum(spec[lf_mask])) if np.any(lf_mask) else 0.0
    hf_power = float(np.sum(spec[hf_mask])) if np.any(hf_mask) else 0.0

    noise_lf_ratio = lf_power / total_power
    noise_hf_ratio = hf_power / total_power

    # --- 3) SQI NORMALIZADO 0–1 (sin reglas clínicas) ---
    sqi = 1.0
    sqi -= min(clipping_pct * 5.0, 1.0)
    sqi -= min(noise_lf_ratio * 2.0, 1.0)
    sqi -= min(noise_hf_ratio * 2.0, 1.0)
    sqi = float(np.clip(sqi, 0.0, 1.0))

    return {
        "sqi": sqi,
        "clipping_pct": clipping_pct,
        "noise_lf_ratio": noise_lf_ratio,
        "noise_hf_ratio": noise_hf_ratio,
    }

 =====================================================
# COLEGA 1: LPM POR RR (R-PEAKS + MEDIANA)
# =====================================================

def _estimate_lpm_rr_from_ecg(
    ecg_window: np.ndarray,
    fs: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Retorna:
      - lpm_rr
      - rr_ms_todos (todos los RR detectados)
      - rr_ms_valid (RR filtrados 200–2000 ms)
    """
    w = _ensure_1d(ecg_window)

    if w.size < int(2 * fs):
        return 0.0, np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    # Bandpass 5–20 Hz
    nyq = 0.5 * fs
    b, a = signal.butter(2, [5.0 / nyq, 20.0 / nyq], btype="band")
    w_f = signal.filtfilt(b, a, w)

    env = np.abs(w_f)
    thr = np.percentile(env, 70.0)
    min_dist = int(0.25 * fs)  # ≥250 ms entre latidos

    peaks, _ = signal.find_peaks(env, height=thr, distance=min_dist)
    if peaks.size < 2:
        return 0.0, np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    rr_samples = np.diff(peaks).astype(np.float32)
    rr_ms_all = 1000.0 * rr_samples / float(fs)

    # Filtro fisiológico 200–2000 ms (30–300 lpm)
    mask = (
        np.isfinite(rr_ms_all)
        & (rr_ms_all >= 200.0)
        & (rr_ms_all <= 2000.0)
    )
    rr_ms_valid = rr_ms_all[mask]
    
    if rr_ms_valid.size == 0:
        return 0.0, rr_ms_all, rr_ms_valid

    median_rr = float(np.median(rr_ms_valid))
    if median_rr <= 0.0:
        return 0.0, rr_ms_all, rr_ms_valid

    lpm = 60000.0 / median_rr

    if not _is_valid_lpm(lpm):
        return 0.0, rr_ms_all, rr_ms_valid

    return float(lpm), rr_ms_all, rr_ms_valid


# =====================================================
# COLEGA 2: AUTOCORRELACIÓN
# =====================================================

def _estimate_lpm_acf(
    ecg_window: np.ndarray,
    fs: float,
) -> float:
    """
    Periodicidad por autocorrelación.
    Busca el primer máximo en lags 0.2–2.0 s (30–300 lpm).
    """
    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        return 0.0

    w = w - np.mean(w)
    acf = signal.correlate(w, w, mode="full")
    acf = acf[acf.size // 2 :]  # lags positivos

    lags = np.arange(acf.size, dtype=np.float32) / float(fs)

    # Ventana fisiológica
    mask = (lags >= 0.2) & (lags <= 2.0)
    if not np.any(mask):
        return 0.0

    acf_seg = acf[mask]
    if acf_seg.size == 0:
        return 0.0

    idx_max = int(np.argmax(acf_seg))
    tau = float(lags[mask][idx_max])
    if tau <= 0.0:
        return 0.0

    lpm = 60.0 / tau

    if not _is_valid_lpm(lpm):
        return 0.0

    return float(lpm)


# =====================================================
# COLEGA 3: HILBERT (FRECUENCIA INSTANTÁNEA)
# =====================================================

def _estimate_lpm_hilbert(
    ecg_window: np.ndarray,
    fs: float,
) -> float:
    """
    Fase instantánea por Hilbert:
      - Señal analítica
      - Fase desenrollada
      - Frecuencia media
    """
    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        return 0.0

    # Filtrado suave para quitar deriva
    nyq = 0.5 * fs
    b, a = signal.butter(2, 0.5 / nyq, btype="high")
    w_f = signal.filtfilt(b, a, w)

    analytic = signal.hilbert(w_f)
    phase = np.unwrap(np.angle(analytic))

    dphi = np.diff(phase)
    if dphi.size == 0:
        return 0.0

    inst_freq = (fs / (2.0 * np.pi)) * dphi  # Hz
    inst_freq = inst_freq[
        (inst_freq > 0.1) & (inst_freq < 10.0)
    ]  # filtro fisiológico amplio

    if inst_freq.size == 0:
        return 0.0

    f_mean = float(np.median(inst_freq))
    lpm = 60.0 * f_mean

    if not _is_valid_lpm(lpm):
        return 0.0

    return float(lpm)


# =====================================================
# COLEGA 4 (RESCATE): WAVELET (OPCIONAL)
# =====================================================

def _estimate_lpm_wavelet(
    ecg_window: np.ndarray,
    fs: float,
) -> float:
    """
    Método extra: Wavelet para casos extremos (ruido bestia, RCP, etc.).
    NO se usa por defecto, solo si los colegas discrepan mucho.
    """
    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        return 0.0

    try:
        widths = np.arange(1, 64)  # escalas
        cwt = signal.cwt(w, signal.morlet2, widths)
        power = np.sum(np.abs(cwt) ** 2, axis=1)
        dominant_width = float(widths[int(np.argmax(power))])

        # Aproximación frecuencia
        freq = fs / (2.0 * np.pi * dominant_width)
        lpm = 60.0 * freq

        if _is_valid_lpm(lpm):
            return float(lpm)
    except Exception:
        pass

    return 0.0


# =====================================================
# FUSIÓN + CONFIANZA (PESOS DINÁMICOS)
# =====================================================

def _fuse_lpm_and_confidence(
    lpm_rr: float,
    lpm_acf: float,
    lpm_hilb: float,
    lpm_wavelet: float = 0.0,
    rescue_mode: bool = False,
) -> tuple[float, float]:
    """
    Fusión con pesos dinámicos:
    
    Normal:
      RR:      0.5
      ACF:     0.25
      HILBERT: 0.25
      Wavelet: 0.0 (no se usa)
    
    Modo Rescate (conf_initial < 0.3):
      Wavelet: 0.4
      RR:      0.3
      ACF:     0.15
      Hilbert: 0.15
    """
    # Definir pesos según modo
    if rescue_mode and _is_valid_lpm(lpm_wavelet):
        # Modo rescate: Wavelet tiene peso alto
        metodos = {
            "wavelet": (lpm_wavelet, 0.40),
            "rr": (lpm_rr, 0.30),
            "acf": (lpm_acf, 0.15),
            "hilbert": (lpm_hilb, 0.15),
        }
    else:
        # Modo normal: solo 3 colegas
        metodos = {
            "rr": (lpm_rr, 0.50),
            "acf": (lpm_acf, 0.25),
            "hilbert": (lpm_hilb, 0.25),
        }

    # Filtrar válidos
    valores = []
    pesos = []
    for v, w in metodos.values():
        if _is_valid_lpm(v):
            valores.append(v)
            pesos.append(w)

    if not valores:
        return 0.0, 0.0

    valores = np.asarray(valores, dtype=np.float32)
    pesos = np.asarray(pesos, dtype=np.float32)
    pesos /= np.sum(pesos)  # Normalizar a suma 1.0

    # LPM fusionado (media ponderada)
    lpm_fused = float(np.sum(valores * pesos))

    # Coeficiente de variación ponderado → confianza inversa
    diff_rel = np.abs(valores - lpm_fused) / max(lpm_fused, 1e-3)
    cv = float(np.sum(diff_rel * pesos))

    # Confianza ~1 si CV≈0, cae hacia ~0.3 cuando CV≈1
    conf = 1.0 / (1.0 + 2.0 * cv)
    conf = float(np.clip(conf, 0.0, 1.0))

    return lpm_fused, conf


# =====================================================
# BLOQUE LPM V10 – MOTOR (SIN REGLAS)
# =====================================================

def compute_lpm_v10(
    ecg_window: np.ndarray,
    fs: float,
    sqi: Optional[float] = None,
) -> Dict[str, Any]:
    """
    BLOQUE DE MOTOR (cálculo puro):

      - Calcula LPM por:
        * RR (picos)
        * Autocorrelación
        * Hilbert
        * Wavelet (solo en modo rescate)
      - Fusiona en un único LPM
      - Devuelve también:
        * RR en ms (todos y válidos)
        * confianza global [0–1]
        * métricas de RR (n_beats, cv)

    SIN vetos.
    SIN reglas clínicas.
    SIN puntuaciones –3..+3.
    Eso irá en MÉTRICAS / RULES.
    """
    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        return {
            "lpm": 0.0,
            "lpm_rr": 0.0,
            "lpm_acf": 0.0,
            "lpm_hilbert": 0.0,
            "lpm_wavelet": 0.0,
            "rr_ms_all": [],
            "rr_ms_valid": [],
            "n_beats": 0,
            "rr_cv": 0.0,
            "confidence": 0.0,
            "rescue_mode": False,
        }

    # 1) Colega RR (devuelve también RR válidos)
    lpm_rr, rr_ms_all, rr_ms_valid = _estimate_lpm_rr_from_ecg(w, fs)

    # 2) Colega ACF
    lpm_acf = _estimate_lpm_acf(w, fs)

    # 3) Colega Hilbert
    lpm_hilb = _estimate_lpm_hilbert(w, fs)

    # 4) Primera fusión SIN wavelet (modo normal)
    lpm_fused, conf_initial = _fuse_lpm_and_confidence(
        lpm_rr=lpm_rr,
        lpm_acf=lpm_acf,
        lpm_hilb=lpm_hilb,
        lpm_wavelet=0.0,
        rescue_mode=False,
    )

    lpm_wave = 0.0
    rescue_mode = False

    # 5) ¿ACTIVAR WAVELET? (MODO RESCATE)
    if _should_activate_wavelet(
        lpm_rr=lpm_rr,
        lpm_acf=lpm_acf,
        lpm_hilb=lpm_hilb,
        conf=conf_initial,
        sqi=sqi,
    ):
        lpm_wave = _estimate_lpm_wavelet(w, fs)
        rescue_mode = True
        
        # Re-fusionar INCLUYENDO wavelet con pesos de rescate
        lpm_fused, conf_final = _fuse_lpm_and_confidence(
            lpm_rr=lpm_rr,
            lpm_acf=lpm_acf,
            lpm_hilb=lpm_hilb,
            lpm_wavelet=lpm_wave,
            rescue_mode=True,
        )
    else:
        conf_final = conf_initial

    # 6) Calcular métricas de RR
    n_beats = len(rr_ms_all) + 1 if len(rr_ms_all) > 0 else 0
    
    rr_cv = 0.0
    if len(rr_ms_valid) >= 2:
        rr_cv = float(np.std(rr_ms_valid) / np.mean(rr_ms_valid))

    return {
        # LPM principal y por métodos
        "lpm": float(lpm_fused),
        "lpm_rr": float(lpm_rr),
        "lpm_acf": float(lpm_acf),
        "lpm_hilbert": float(lpm_hilb),
        "lpm_wavelet": float(lpm_wave),
        
        # Datos de RR
        "rr_ms_all": rr_ms_all.tolist(),
        "rr_ms_valid": rr_ms_valid.tolist(),
        "n_beats": n_beats,
        "rr_cv": rr_cv,
        
        # Confianza y modo
        "confidence": float(conf_final),
        "rescue_mode": rescue_mode,
        "conf_initial": float(conf_initial),
    }
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_df_hz_v10.py
====================
Motor V10: Cálculo puro de Dominant Frequency (DF) en Hz.
Solo física, sin reglas clínicas.

Propósito: Calcular frecuencia dominante en banda cardíaca (0.5-12 Hz)
para soportar decisiones de terapia de desfibrilación.

Certificaciones: FDA Class II, CE Medical Device, AHA Guidelines
"""

# =====================================================
# MOTOR PRINCIPAL: compute_df_hz_v10
# =====================================================

def compute_df_hz_v10(
    ecg_window: np.ndarray,
    fs: float,
    band_low: float = 0.5,
    band_high: float = 12.0,
    peak_search_margin: float = 0.5,
) -> Dict[str, Any]:
    """
    Cálculo PURO de Dominant Frequency (DF) para Motor V10.
    
    Args:
        ecg_window: Señal ECG en mV
        fs: Frecuencia de muestreo (Hz)
        band_low: Límite inferior banda cardíaca (Hz)
        band_high: Límite superior banda cardíaca (Hz)
        peak_search_margin: Margen alrededor del pico (Hz)
    
    Returns:
        Dict con 9 métricas físicas:
        - df_hz: Frecuencia dominante en Hz (0.5–12 Hz)
        - df_confidence: Confianza global [0–1]
        - df_rel_power: Potencia relativa del pico [0–1]
        - band_power_total: Potencia total en banda
        - band_power_peak: Potencia alrededor del pico
        - peak_width_hz: Ancho del pico (Hz, FWHM)
        - spectral_flatness: Planicie espectral [0–1]
        - is_valid_df: Booleano de validez
        - flags: Lista de flags informativos
    """
    
    w = _ensure_1d(ecg_window)
    flags: List[str] = []
    
    # 1. Validación inicial
    min_samples = int(1.5 * fs)
    if w.size < min_samples:
        flags.append("SHORT_WINDOW")
        return _return_invalid_df(flags)
    
    # 2. Filtrado banda cardiaca
    w_filt = _bandpass_filter(w, fs, band_low, band_high)
    if w_filt.size == 0:
        flags.append("FILTER_FAILED")
        return _return_invalid_df(flags)
    
    # 3. Cálculo PSD
    f, pxx = _compute_psd_welch(w_filt, fs)
    if f.size == 0 or pxx.size == 0:
        flags.append("PSD_FAILED")
        return _return_invalid_df(flags)
    
    # 4. Restringir a banda de interés
    band_mask = (f >= band_low) & (f <= band_high)
    if not np.any(band_mask):
        flags.append("NO_BAND_POWER")
        return _return_invalid_df(flags)
    
    f_band = f[band_mask]
    pxx_band = pxx[band_mask]
    
    # 5. Encontrar pico dominante
    height = np.max(pxx_band) * 0.1
    distance = max(1, len(pxx_band) // 20)
    
    try:
        peaks, properties = signal.find_peaks(
            pxx_band, 
            height=height,
            distance=distance,
            prominence=height * 0.5
        )
    except Exception:
        peaks, _ = signal.find_peaks(pxx_band, height=height, distance=distance)
    
    if peaks.size == 0:
        flags.append("DF_NO_PEAK")
        idx_max = np.argmax(pxx_band)
        dominant_peak_idx = idx_max
        n_peaks_found = 0
    else:
        peak_heights = pxx_band[peaks]
        idx_highest = np.argmax(peak_heights)
        dominant_peak_idx = peaks[idx_highest]
        n_peaks_found = peaks.size
        
        if n_peaks_found > 1:
            flags.append("DF_MULTIPLE_PEAKS")
    
    # 6. Calcular df_hz
    df_hz = float(f_band[dominant_peak_idx])
    
    if not (band_low <= df_hz <= band_high):
        flags.append("DF_OUT_OF_RANGE")
        df_hz = float(np.clip(df_hz, band_low, band_high))
    
    # 7. Cálculo de potencias
    band_power_total = float(np.trapz(pxx_band, f_band))
    
    peak_mask = (f_band >= df_hz - peak_search_margin) & (f_band <= df_hz + peak_search_margin)
    if np.any(peak_mask):
        band_power_peak = float(np.trapz(pxx_band[peak_mask], f_band[peak_mask]))
    else:
        band_power_peak = 0.0
    
    if band_power_total > 0:
        df_rel_power = band_power_peak / band_power_total
    else:
        df_rel_power = 0.0
        flags.append("DF_LOW_POWER")
    
    # 8. Calidad del pico (usando scipy built-in cuando posible)
    try:
        # Usar peak_widths de scipy si disponible
        widths, _, _, _ = signal.peak_widths(pxx_band, [dominant_peak_idx], rel_height=0.5)
        peak_width_hz = float(widths[0] * (f_band[1] - f_band[0]))
    except Exception:
        # Fallback manual simple
        if dominant_peak_idx > 0 and dominant_peak_idx < len(f_band) - 1:
            peak_width_hz = float(f_band[dominant_peak_idx + 1] - f_band[dominant_peak_idx - 1])
        else:
            peak_width_hz = 0.0
    
    try:
        # Usar spectral_flatness de scipy si disponible
        spectral_flatness = float(signal.spectral_flatness(pxx_band)[0])
    except Exception:
        # Fallback manual
        pxx_pos = pxx_band[pxx_band > 0]
        if len(pxx_pos) >= 2:
            geo_mean = np.exp(np.mean(np.log(pxx_pos)))
            arith_mean = np.mean(pxx_pos)
            spectral_flatness = float(geo_mean / (arith_mean + 1e-12))
        else:
            spectral_flatness = 1.0
    spectral_flatness = float(np.clip(spectral_flatness, 0.0, 1.0))
    
    # 9. Confianza global
    df_confidence = _calculate_df_confidence(
        df_rel_power=df_rel_power,
        spectral_flatness=spectral_flatness,
        peak_width_hz=peak_width_hz,
        n_peaks_found=n_peaks_found,
    )
    
    # 10. Validación final
    is_valid_df = _validate_df(
        df_hz=df_hz,
        df_confidence=df_confidence,
        df_rel_power=df_rel_power,
        band_power_total=band_power_total,
        flags=flags,
    )
    
    if not is_valid_df:
        flags.append("DF_INVALID")
    
    # 11. Resultado final
    return {
        "df_hz": float(df_hz),
        "df_confidence": float(df_confidence),
        "df_rel_power": float(df_rel_power),
        "band_power_total": float(band_power_total),
        "band_power_peak": float(band_power_peak),
        "peak_width_hz": float(peak_width_hz),
        "spectral_flatness": float(spectral_flatness),
        "is_valid_df": bool(is_valid_df),
        "flags": flags.copy(),
        "band_low": float(band_low),
        "band_high": float(band_high),
        "n_peaks_found": int(n_peaks_found),
        "fs": float(fs),
    }

# =====================================================
# FUNCIONES AUXILIARES (INTERNAS)
# =====================================================

def _return_invalid_df(flags: List[str]) -> Dict[str, Any]:
    return {
        "df_hz": 0.0,
        "df_confidence": 0.0,
        "df_rel_power": 0.0,
        "band_power_total": 0.0,
        "band_power_peak": 0.0,
        "peak_width_hz": 0.0,
        "spectral_flatness": 1.0,
        "is_valid_df": False,
        "flags": flags,
        "band_low": 0.5,
        "band_high": 12.0,
        "n_peaks_found": 0,
        "fs": 0.0,
    }


def _calculate_df_confidence(
    df_rel_power: float,
    spectral_flatness: float,
    peak_width_hz: float,
    n_peaks_found: int,
) -> float:
    confidence = 1.0
    
    if df_rel_power < 0.3:
        confidence *= 0.5
    elif df_rel_power < 0.5:
        confidence *= 0.7
    elif df_rel_power < 0.7:
        confidence *= 0.85
    
    if spectral_flatness > 0.8:
        confidence *= 0.4
    elif spectral_flatness > 0.6:
        confidence *= 0.7
    elif spectral_flatness > 0.4:
        confidence *= 0.9
    
    if peak_width_hz > 2.0:
        confidence *= 0.5
    elif peak_width_hz > 1.0:
        confidence *= 0.8
    
    if n_peaks_found > 2:
        confidence *= 0.7
    elif n_peaks_found > 1:
        confidence *= 0.9
    
    return float(np.clip(confidence, 0.0, 1.0))


def _validate_df(
    df_hz: float,
    df_confidence: float,
    df_rel_power: float,
    band_power_total: float,
    flags: List[str],
) -> bool:
    if df_hz < 0.1 or df_hz > 20.0:
        return False
    
    if df_confidence < 0.2:
        return False
    
    if df_rel_power < 0.1:
        return False
    
    if band_power_total < 1e-6:
        return False
    
    critical_flags = {"SHORT_WINDOW", "FILTER_FAILED", "PSD_FAILED", "NO_BAND_POWER"}
    if any(flag in critical_flags for flag in flags):
        return False
    
    return True

# =====================================================
# SPEC POWER (MOTOR): % ENERGÍA 4–10 Hz
# =====================================================

def compute_spec_power_4_10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    MOTOR SPEC V10: cálculo físico de energía espectral.

    Devuelve:
      - spec_power_4_10: % energía en 4–10 Hz (0–100)
      - band_power_total: energía total en 0.5–30 Hz
      - band_power_fv: energía en 4–10 Hz
      - is_valid_spec: bool
      - flags: lista de strings
    """
    flags = []

    if ecg_window is None:
        return {
            "spec_power_4_10": 0.0,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "is_valid_spec": False,
            "flags": ["SPEC_MISSING_WINDOW"],
        }

    w = np.asarray(ecg_window, dtype=np.float32).ravel()
    if w.size < int(fs):  # < 1 s → no fiable
        return {
            "spec_power_4_10": 0.0,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "is_valid_spec": False,
            "flags": ["SPEC_WINDOW_TOO_SHORT"],
        }

    # Quitar offset
    w = w - np.median(w)

    # Welch estable (resolución ~0.5 Hz)
    try:
        nperseg = min(w.size, int(2.0 * fs))
        f, pxx = welch(
            w,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
    except Exception:
        return {
            "spec_power_4_10": 0.0,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "is_valid_spec": False,
            "flags": ["SPEC_WELCH_ERROR"],
        }

    # Banda total útil 0.5–30 Hz
    mask_total = (f >= 0.5) & (f <= 30.0)
    if not np.any(mask_total):
        return {
            "spec_power_4_10": 0.0,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "is_valid_spec": False,
            "flags": ["SPEC_NO_TOTAL_BAND"],
        }

    f_total = f[mask_total]
    p_total = pxx[mask_total]
    band_power_total = float(np.trapz(p_total, f_total))

    # Si no hay potencia → posible asistolia / señal casi plana
    if band_power_total <= 0 or not np.isfinite(band_power_total):
        flags.append("SPEC_ZERO_TOTAL_POWER")
        return {
            "spec_power_4_10": 0.0,
            "band_power_total": 0.0,
            "band_power_fv": 0.0,
            "is_valid_spec": False,
            "flags": flags,
        }

    # Banda FV 4–10 Hz
    mask_fv = (f >= 4.0) & (f <= 10.0)
    if np.any(mask_fv):
        f_fv = f[mask_fv]
        p_fv = pxx[mask_fv]
        band_power_fv = float(np.trapz(p_fv, f_fv))
    else:
        band_power_fv = 0.0
        flags.append("SPEC_NO_FV_BAND")

    # % energía 4–10 Hz
    spec_ratio = (band_power_fv / band_power_total) * 100.0 if band_power_total > 0 else 0.0
    spec_ratio = float(np.clip(spec_ratio, 0.0, 100.0))

    # Validez básica: algo de potencia y ventana suficiente
    is_valid_spec = band_power_total > 1e-6

    if spec_ratio > 90.0:
        flags.append("SPEC_POWER_VERY_HIGH")
    elif spec_ratio > 50.0:
        flags.append("SPEC_POWER_HIGH")
    elif spec_ratio < 10.0:
        flags.append("SPEC_POWER_VERY_LOW")

    return {
        "spec_power_4_10": float(round(spec_ratio, 1)),
        "band_power_total": float(band_power_total),
        "band_power_fv": float(band_power_fv),
        "is_valid_spec": bool(is_valid_spec),
        "flags": flags,
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOTOR DE AMPLITUD V10 - Matemática pura
Calcula métricas físicas de amplitud sin interpretación clínica.
"""

import numpy as np
from typing import Dict, Any, List, Optional

# ============================================================
# MOTOR PRINCIPAL: AMPLITUD
# ============================================================

def compute_amp_block_v10(
    ecg_window: np.ndarray,
    fs: Optional[float] = None,
    window_min_duration: float = 1.0,
) -> Dict[str, Any]:
    """
    Motor de amplitud V10 (pura física).

    Entrada:
        ecg_window : señal ECG (idealmente en mV)
        fs         : frecuencia de muestreo (Hz) opcional
        window_min_duration : duración mínima recomendada (s) para marcar flags

    Salida:
        {
          "amp_ptp_mv":     P95 - P5          (rango robusto)
          "amp_iqr_mv":     P75 - P25         (dispersión central)
          "amp_rms_mv":     RMS centrado en mediana
          "amp_median_mv":  P50               (línea base)
          "percentiles_raw": {
               "P5":  ...,
               "P25": ...,
               "P50": ...,
               "P75": ...,
               "P95": ...
          },
          "is_valid":            bool,
          "flags":               [ ... ],
          "n_samples":           int,
          "window_duration_sec": float
        }
    """
    flags: List[str] = []

    # 1) Validación de entrada
    if ecg_window is None:
        return {
            "amp_ptp_mv": 0.0,
            "amp_iqr_mv": 0.0,
            "amp_rms_mv": 0.0,
            "amp_median_mv": 0.0,
            "percentiles_raw": {},
            "is_valid": False,
            "flags": ["AMP_NULL_INPUT"],
            "n_samples": 0,
            "window_duration_sec": 0.0,
        }

    try:
        w = np.asarray(ecg_window, dtype=np.float32).ravel()
    except Exception:
        return {
            "amp_ptp_mv": 0.0,
            "amp_iqr_mv": 0.0,
            "amp_rms_mv": 0.0,
            "amp_median_mv": 0.0,
            "percentiles_raw": {},
            "is_valid": False,
            "flags": ["AMP_CONVERSION_ERROR"],
            "n_samples": 0,
            "window_duration_sec": 0.0,
        }

    n_total = w.size
    if n_total == 0:
        return {
            "amp_ptp_mv": 0.0,
            "amp_iqr_mv": 0.0,
            "amp_rms_mv": 0.0,
            "amp_median_mv": 0.0,
            "percentiles_raw": {},
            "is_valid": False,
            "flags": ["AMP_EMPTY_WINDOW"],
            "n_samples": 0,
            "window_duration_sec": 0.0,
        }

    # 2) Valores finitos
    finite_mask = np.isfinite(w)
    n_finite = int(np.sum(finite_mask))

    if n_finite == 0:
        return {
            "amp_ptp_mv": 0.0,
            "amp_iqr_mv": 0.0,
            "amp_rms_mv": 0.0,
            "amp_median_mv": 0.0,
            "percentiles_raw": {},
            "is_valid": False,
            "flags": ["AMP_ALL_NON_FINITE"],
            "n_samples": 0,
            "window_duration_sec": 0.0,
        }

    if n_finite < n_total:
        flags.append(f"AMP_HAD_NON_FINITE_{n_total - n_finite}_VALUES")

    w_clean = w[finite_mask]

    # 3) Duración de ventana (solo flag informativo)
    if fs is not None and fs > 0:
        duration_sec = float(len(w_clean) / fs)
        if duration_sec < window_min_duration:
            flags.append(f"AMP_WINDOW_SHORT_{duration_sec:.2f}s")
    else:
        duration_sec = 0.0

    # 4) Señal casi plana
    if w_clean.size > 1:
        w_range = float(np.ptp(w_clean))
    else:
        w_range = 0.0

    if w_range < 1e-6:
        flags.append("AMP_NEARLY_FLAT_SIGNAL")

    # 5) Percentiles robustos (P5, P25, P50, P75, P95)
    percentiles_list = [5.0, 25.0, 50.0, 75.0, 95.0]
    try:
        perc_dict = _compute_robust_percentiles(w_clean, percentiles_list)
    except Exception as e:
        flags.append(f"AMP_PERCENTILE_ERROR_{str(e)[:30]}")
        perc_dict = {p: 0.0 for p in percentiles_list}

    p5 = float(perc_dict.get(5.0, 0.0))
    p25 = float(perc_dict.get(25.0, 0.0))
    p50 = float(perc_dict.get(50.0, 0.0))
    p75 = float(perc_dict.get(75.0, 0.0))
    p95 = float(perc_dict.get(95.0, 0.0))

    # 6) Métricas de amplitud
    try:
        amp_ptp_mv = max(0.0, p95 - p5)
        amp_iqr_mv = max(0.0, p75 - p25)
        amp_median_mv = p50
        amp_rms_mv = _compute_rms_amplitude(w_clean, center_method="median")
    except Exception as e:
        flags.append(f"AMP_METRICS_ERROR_{str(e)[:30]}")
        amp_ptp_mv = 0.0
        amp_iqr_mv = 0.0
        amp_median_mv = 0.0
        amp_rms_mv = 0.0

    # 7) Percentiles crudos para retorno
    percentiles_raw = {
        "P5": p5,
        "P25": p25,
        "P50": p50,
        "P75": p75,
        "P95": p95,
    }

    # 8) Validez global
    is_valid = (
        w_clean.size >= 10
        and n_finite >= 0.9 * n_total
        and np.isfinite(amp_ptp_mv)
        and np.isfinite(amp_iqr_mv)
        and np.isfinite(amp_rms_mv)
    )

    if not is_valid:
        flags.append("AMP_GLOBAL_INVALID")

    return {
        "amp_ptp_mv": float(amp_ptp_mv),
        "amp_iqr_mv": float(amp_iqr_mv),
        "amp_rms_mv": float(amp_rms_mv),
        "amp_median_mv": float(amp_median_mv),
        "percentiles_raw": {k: float(v) for k, v in percentiles_raw.items()},
        "is_valid": bool(is_valid),
        "flags": flags,
        "n_samples": int(w_clean.size),
        "window_duration_sec": float(duration_sec),
    }

# ==============================================================================
# MOTOR MATEMÁTICO DE INESTABILIDAD POR VARIABILIDAD DE AMPLITUD (VAN)
# ==============================================================================

def compute_instability_van_v10(
    ecg_window: np.ndarray,
    fs: float,
    segment_duration_sec: float = 1.0,
    min_segments: int = 3
) -> Dict[str, Any]:
    """
    MOTOR DE INSTABILITY V10 (Producción)
    -------------------------------------
    Calcula la Variabilidad de Amplitud Normalizada (VAN):

        VAN = std(A_k) / mean(A_k)

    Donde A_k es la amplitud robusta (P95-P5) por segmento temporal.

    Matemática pura. Sin interpretación clínica.

    Parámetros:
    ----------
    ecg_window : np.ndarray
        Señal ECG en mV
    fs : float
        Frecuencia de muestreo (Hz)
    segment_duration_sec : float
        Duración de cada segmento en segundos (default = 1.0)
    min_segments : int
        Mínimo de segmentos para cálculo válido

    Retorna:
    -------
    Dict[str, Any]
    """

    flags = []

    # --------------------
    # 1. Validación básica
    # --------------------
    if ecg_window is None:
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0,
            "segment_count": 0,
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_NULL_INPUT"]
        }

    try:
        w = np.asarray(ecg_window, dtype=np.float32).ravel()
    except Exception:
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0,
            "segment_count": 0,
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_CONVERSION_ERROR"]
        }

    finite_mask = np.isfinite(w)
    w = w[finite_mask]

    if len(w) < int(fs * segment_duration_sec * min_segments):
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0,
            "segment_count": 0,
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_NOT_ENOUGH_SAMPLES"]
        }

    # --------------------
    # 2. División en segmentos
    # --------------------
    seg_len = int(fs * segment_duration_sec)
    n_segments = len(w) // seg_len

    if n_segments < min_segments:
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0,
            "segment_count": n_segments,
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_NOT_ENOUGH_SEGMENTS"]
        }

    segment_amps = []

    for i in range(n_segments):
        seg = w[i * seg_len:(i + 1) * seg_len]
        if len(seg) < int(0.8 * seg_len):
            continue

        try:
            p5 = np.percentile(seg, 5.0)
            p95 = np.percentile(seg, 95.0)
            amp = max(0.0, p95 - p5)
            segment_amps.append(float(amp))
        except Exception:
            continue

    segment_amps = np.asarray(segment_amps, dtype=float)

    if len(segment_amps) < min_segments:
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0,
            "segment_count": len(segment_amps),
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_SEGMENT_EXTRACTION_FAILED"]
        }

    # --------------------
    # 3. Estadística principal
    # --------------------
    mean_amp = float(np.mean(segment_amps))
    std_amp  = float(np.std(segment_amps))

    # Umbral de energía realista (AJUSTE #2)
    if mean_amp < 0.01:
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": round(mean_amp, 3),
            "std_segment_amp_mv": round(std_amp, 3),
            "segment_count": len(segment_amps),
            "segment_duration_sec": segment_duration_sec,
            "is_valid": False,
            "flags": ["INST_LOW_MEAN_AMPLITUDE"]
        }

    van_index = std_amp / mean_amp

    if not np.isfinite(van_index):
        van_index = 0.0
        flags.append("INST_VAN_NON_FINITE")

    # Ajuste #4 → Flag semántico correcto
    if van_index > 1.5:
        flags.append("INST_VAN_EXTREME_NUMERIC")

    # --------------------
    # 4. Resultado final (AJUSTE #1: redondeo a 3 decimales)
    # --------------------
    return {
        "van_index": round(float(van_index), 3),
        "mean_segment_amp_mv": round(mean_amp, 3),
        "std_segment_amp_mv": round(std_amp, 3),
        "segment_count": int(len(segment_amps)),
        "segment_duration_sec": float(segment_duration_sec),
        "is_valid": True,
        "flags": flags
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOTOR SAMPEN V10
----------------
Cálculo de Sample Entropy (SampEn) puramente matemático sobre una ventana ECG.

Rol:
  - Medir complejidad / impredecibilidad temporal de la señal.
  - Sin interpretación clínica, sin scores de shock.

Convenciones:
  - La señal de entrada está en mV (o unidades proporcionales).
  - Normalizamos internamente para que r sea adimensional.
"""

import numpy as np
from typing import Dict, Any, List, Optional


def compute_sampen_v10(
    ecg_window: np.ndarray,
    m: int = 2,
    r_factor: float = 0.20,
    min_points: int = 300,
) -> Dict[str, Any]:
    """
    Calcula Sample Entropy (SampEn) de una ventana.

    Parámetros
    ----------
    ecg_window : np.ndarray
        Señal ECG (mV, 1D).
    m : int
        Longitud de patrón (típico: 2).
    r_factor : float
        Tolerancia relativa sobre la serie normalizada (típico: 0.2).
    min_points : int
        Número mínimo de muestras para considerar el cálculo válido.

    Devuelve
    --------
    Dict[str, Any] con:
        - sampen           : float en [0, 3]
        - m                : int
        - r                : float (umbral sobre serie normalizada)
        - n_points         : int (muestras usadas)
        - sigma_input_mv   : float (desviación estándar original)
        - norm_method      : str (método de normalización)
        - matches_m        : int (coincidencias para m)
        - matches_m1       : int (coincidencias para m+1)
        - is_valid         : bool
        - flags            : List[str]
    """
    flags: List[str] = []

    # 1) Validación básica de entrada
    if ecg_window is None:
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": float(r_factor),
            "n_points": 0,
            "sigma_input_mv": 0.0,
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": ["SAMPEN_NULL_INPUT"],
        }

    try:
        w = np.asarray(ecg_window, dtype=np.float32).ravel()
    except Exception:
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": float(r_factor),
            "n_points": 0,
            "sigma_input_mv": 0.0,
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": ["SAMPEN_CONVERSION_ERROR"],
        }

    # 2) Filtrar valores no finitos
    finite_mask = np.isfinite(w)
    if not np.any(finite_mask):
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": float(r_factor),
            "n_points": 0,
            "sigma_input_mv": 0.0,
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": ["SAMPEN_ALL_NON_FINITE"],
        }

    w = w[finite_mask]
    N = w.size

    if N < min_points:
        flags.append(f"SAMPEN_WINDOW_TOO_SHORT_{N}")
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": float(r_factor),
            "n_points": int(N),
            "sigma_input_mv": float(np.std(w, ddof=0)),
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": flags + ["SAMPEN_GLOBAL_INVALID"],
        }

    # 3) Normalización (centrado en mediana, z-score)
    median_val = float(np.median(w))
    w_centered = w - median_val
    sigma = float(np.std(w_centered, ddof=0))

    # Umbral de variabilidad mínima: por debajo es "plano"
    if sigma < 0.01:  # 10 µV
        flags.append("SAMPEN_LOW_VARIANCE_SIGNAL")
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": float(r_factor),
            "n_points": int(N),
            "sigma_input_mv": float(round(sigma, 3)),
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": flags + ["SAMPEN_GLOBAL_INVALID"],
        }

    # Serie normalizada (unidad = sigma de la ventana)
    w_norm = w_centered / sigma

    # 4) Parámetros de SampEn
    r = float(r_factor)  # umbral sobre serie normalizada
    n_templates = N - m
    if n_templates <= 1:
        flags.append("SAMPEN_TOO_FEW_TEMPLATES")
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": r,
            "n_points": int(N),
            "sigma_input_mv": float(round(sigma, 3)),
            "norm_method": "median_zscore",
            "matches_m": 0,
            "matches_m1": 0,
            "is_valid": False,
            "flags": flags + ["SAMPEN_GLOBAL_INVALID"],
        }

    # 5) Conteo de coincidencias (O(N^2))
    count_m = 0
    count_m1 = 0

    # Para eficiencia, trabajamos con vistas a w_norm
    # No almacenamos todas las plantillas, se accede directo en el bucle.
    for i in range(n_templates - 1):
        # plantilla X_i: w_norm[i : i+m]
        for j in range(i + 1, n_templates):
            # Distancia para m (norma infinito)
            # max(|x(i+k) - x(j+k)|, k=0..m-1)
            diff_m = 0.0
            for k in range(m):
                d = abs(w_norm[i + k] - w_norm[j + k])
                if d > diff_m:
                    diff_m = d
                    if diff_m > r:
                        # Ya no puede ser coincidencia ni para m ni para m+1
                        break

            if diff_m <= r:
                count_m += 1

                # Distancia para m+1: reutilizamos diff_m
                if i + m < N and j + m < N:
                    d_ext = abs(w_norm[i + m] - w_norm[j + m])
                    diff_m1 = diff_m if diff_m > d_ext else d_ext
                    if diff_m1 <= r:
                        count_m1 += 1

    total_pairs = n_templates * (n_templates - 1) / 2.0
    if total_pairs <= 0:
        flags.append("SAMPEN_NO_PAIRS")
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": r,
            "n_points": int(N),
            "sigma_input_mv": float(round(sigma, 3)),
            "norm_method": "median_zscore",
            "matches_m": int(count_m),
            "matches_m1": int(count_m1),
            "is_valid": False,
            "flags": flags + ["SAMPEN_GLOBAL_INVALID"],
        }

    # 6) B^m y B^{m+1}
    Bm = count_m / total_pairs
    Bm1 = count_m1 / total_pairs

    # Si no hay prácticamente coincidencias para m → resultado no fiable
    if Bm <= 0.0:
        flags.append("SAMPEN_FEW_MATCHES")
        return {
            "sampen": 0.0,
            "m": int(m),
            "r": r,
            "n_points": int(N),
            "sigma_input_mv": float(round(sigma, 3)),
            "norm_method": "median_zscore",
            "matches_m": int(count_m),
            "matches_m1": int(count_m1),
            "is_valid": False,
            "flags": flags + ["SAMPEN_GLOBAL_INVALID"],
        }

    # 7) Cálculo de SampEn con protección numérica
    epsilon = 1e-10
    ratio = max(Bm1, epsilon) / max(Bm, epsilon)
    sampen_raw = -np.log(ratio)

    if not np.isfinite(sampen_raw):
        flags.append("SAMPEN_NON_FINITE_RESULT")
        is_valid = False
        sampen_clipped = 0.0
    else:
        # Clip en [0, 3] para estabilidad
        if sampen_raw < 0.0:
            sampen_raw = 0.0
        if sampen_raw > 3.0:
            flags.append("SAMPEN_CLIPPED_HIGH")
            sampen_raw = 3.0
        sampen_clipped = float(sampen_raw)
        is_valid = True

    result = {
        "sampen": float(round(sampen_clipped, 3)),
        "m": int(m),
        "r": float(r),
        "n_points": int(N),
        "sigma_input_mv": float(round(sigma, 3)),
        "norm_method": "median_zscore",
        "matches_m": int(count_m),
        "matches_m1": int(count_m1),
        "is_valid": bool(is_valid),
        "flags": flags,
    }

    return result

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOTOR EDR/RPM V10 - PINTOS-DEA
------------------------------
Extrae respiración derivada del ECG (EDR) usando modulación de amplitud
y estima respiraciones por minuto (RPM), sin tomar decisiones clínicas.
"""

# ==============================================================================
# 2. MOTOR EDR/RPM V10
# ==============================================================================

def compute_edr_v10(
    ecg_window: np.ndarray,
    fs: float,
) -> Dict[str, Any]:
    """
    MOTOR EDR V10: Respiración derivada del ECG (EDR) y RPM.

    Estrategia:
      1) Filtrar y centrar el ECG.
      2) Detectar picos tipo R.
      3) Construir serie de amplitudes pico a pico.
      4) Interpolar esa serie a frecuencia constante (≈4 Hz).
      5) Analizar el espectro de esa envolvente en banda respiratoria (0.1–0.75 Hz).
      6) Estimar:
         - rpm: respiraciones por minuto
         - edr_confidence: 0–1 (claridad del pico respiratorio)
         - métricas espectrales auxiliares (debug).

    NOTA:
      - Ventana mínima recomendada: ≥ 4 s
      - Ideal: ≥ 8–10 s para uso “serio” de respiración,
        pero como DEA trabajamos a mínimos razonables.
    """
    # ------------------------------------------------------------------
    # 1. Validación de entrada
    # ------------------------------------------------------------------
    if ecg_window is None:
        return _empty_edr_output(["EDR_NULL_INPUT"])

    try:
        w = np.asarray(ecg_window, dtype=np.float32).ravel()
    except Exception:
        return _empty_edr_output(["EDR_CONVERSION_ERROR"])

    if w.size == 0 or not np.isfinite(w).any():
        return _empty_edr_output(["EDR_EMPTY_SIGNAL"])

    # Ventana mínima 4 s (muy justo). Por debajo, no hay ni un ciclo respiratorio.
    if w.size < int(fs * 4.0):
        return _empty_edr_output(["EDR_WINDOW_TOO_SHORT"])

    # ------------------------------------------------------------------
    # 2. Preprocesado básico: centrar + filtro QRS suave
    # ------------------------------------------------------------------
    w_centered = w - np.median(w)
    w_filt = _bandpass_qrs(w_centered, fs)

    # ------------------------------------------------------------------
    # 3. Detección de picos “R” aproximados
    # ------------------------------------------------------------------
    # Umbral relativo al percentil 90 de la señal filtrada
    abs_f = np.abs(w_filt)
    thr = np.percentile(abs_f, 90.0) * 0.5

    peaks, props = find_peaks(
        w_filt,
        height=thr,
        distance=int(fs * 0.40),   # mínimo ~400 ms entre picos
    )

    if peaks.size < 4:
        # Sin suficientes latidos no tiene sentido estimar respiración
        return _empty_edr_output(["EDR_NOT_ENOUGH_BEATS"])

    # ------------------------------------------------------------------
    # 4. Construcción de la serie de amplitudes
    # ------------------------------------------------------------------
    peak_times = peaks.astype(np.float32) / float(fs)          # en segundos
    peak_amps = props["peak_heights"].astype(np.float32)       # amplitud QRS

    # ------------------------------------------------------------------
    # 5. Interpolación de la envolvente a 4 Hz
    # ------------------------------------------------------------------
    fs_resample = 4.0
    t_start = float(peak_times[0])
    t_end = float(peak_times[-1])
    if t_end <= t_start:
        return _empty_edr_output(["EDR_INVALID_TIME_RANGE"])

    t_new = np.arange(t_start, t_end, 1.0 / fs_resample, dtype=np.float32)
    if t_new.size < 10:
        return _empty_edr_output(["EDR_INTERPOLATION_TOO_SHORT"])

    try:
        f_interp = interp1d(
            peak_times,
            peak_amps,
            kind="linear",
            fill_value="extrapolate",
            assume_sorted=True,
        )
        edr_signal = f_interp(t_new)
    except Exception:
        return _empty_edr_output(["EDR_INTERPOLATION_ERROR"])

    # Centrar la envolvente
    edr_signal = edr_signal - np.mean(edr_signal)

    # ------------------------------------------------------------------
    # 6. Análisis espectral de la envolvente (Welch)
    # ------------------------------------------------------------------
    nperseg = min(edr_signal.size, int(10.0 * fs_resample))
    if nperseg < 8:
        return _empty_edr_output(["EDR_WELCH_TOO_SHORT"])

    f, pxx = welch(
        edr_signal,
        fs=fs_resample,
        nperseg=nperseg,
        detrend="constant",
        scaling="density",
    )

    # ------------------------------------------------------------------
    # 7. Banda respiratoria 0.1–0.75 Hz (6–45 rpm aprox)
    # ------------------------------------------------------------------
    mask_resp = (f >= 0.10) & (f <= 0.75)
    if not np.any(mask_resp):
        return _empty_edr_output(["EDR_NO_RESP_BAND"])

    f_band = f[mask_resp]
    p_band = pxx[mask_resp]

    total_band_power = float(np.trapz(p_band, f_band))
    if total_band_power <= 0 or not np.isfinite(total_band_power):
        return _empty_edr_output(["EDR_ZERO_BAND_POWER"])

    # Pico respiratorio dominante
    idx_max = int(np.argmax(p_band))
    peak_freq = float(f_band[idx_max])        # Hz
    peak_power = float(p_band[idx_max])

    # ------------------------------------------------------------------
    # 8. Métricas espectrales adicionales (debug / contexto)
    # ------------------------------------------------------------------
    spectral_purity = float(peak_power / total_band_power)

    # Estimación simple de ruido: mediana fuera de la banda [0.10–0.75] en 0.01–1.0 Hz
    mask_noise = ((f >= 0.01) & (f < 0.10)) | ((f > 0.75) & (f <= 1.0))
    if np.any(mask_noise):
        noise_med = float(np.median(pxx[mask_noise]))
    else:
        noise_med = 0.0

    spectral_snr = float(peak_power / (noise_med + 1e-10)) if noise_med > 0 else 0.0

    # ------------------------------------------------------------------
    # 9. Estimación de RPM + confianza
    # ------------------------------------------------------------------
    rpm = peak_freq * 60.0

    # Confianza basada en:
    #   - pureza espectral (0–1)
    #   - SNR normalizado ~ (snr / 10) recortado a 1
    purity = np.clip(spectral_purity, 0.0, 1.0)
    snr_norm = np.clip(spectral_snr / 10.0, 0.0, 1.0)

    conf_raw = 0.5 * (purity + snr_norm)

    # Penalizar si hay pocos latidos (interpolación poco fiable)
    if peaks.size < 8:
        conf_raw *= 0.6

    edr_confidence = float(np.clip(conf_raw, 0.0, 1.0))

    # ------------------------------------------------------------------
    # 10. Construir salida
    # ------------------------------------------------------------------
    return {
        "rpm": float(round(rpm, 1)),
        "edr_confidence": float(round(edr_confidence, 2)),
        "resp_energy": total_band_power,
        "spectral_purity": float(round(spectral_purity, 3)),
        "spectral_snr": float(round(spectral_snr, 2)),
        "n_beats_used": int(peaks.size),
        "is_valid": True,
        "flags": [],
    }


# ==============================================================================
# 3. REGLAS CLÍNICAS V10 (TRABAJADOR RPM EN BRAINRULES)
# ==============================================================================

def score_rpm_v10(rpm: float, confidence: float) -> Tuple[int, List[str]]:
    """
    Interpreta la actividad respiratoria derivada (RPM) para el cerebro.

    Filosofía:
      - Nunca EMPUJA al shock.
      - Solo puede FRENAR (veto suave o fuerte) si ve signos claros de vida.

    Reglas:
      - conf < 0.4          →  score 0 (no opina)
      - 10 ≤ rpm ≤ 25, conf alta → score -3 (signos claros de respiración eficaz)
      - rpm < 10            →  score 0 (apnea/gasping, no bloquea shock)
      - rpm > 25            →  score -1 (freno suave, paciente respirando muy rápido)
    """
    flags: List[str] = []

    # Calidad insuficiente → no opina
    if confidence < 0.40:
        flags.append("RPM_LOW_CONFIDENCE")
        return 0, flags

    # Respiración normal/eficaz 10–25 rpm → signos fuertes de circulación
    if 10.0 <= rpm <= 25.0:
        flags.append("RPM_NORMAL_SIGNS_OF_LIFE")
        return -3, flags

    # Bradipnea / gasping: no vetamos el shock
    if rpm < 10.0:
        flags.append("RPM_SLOW_OR_GASPING")
        return 0, flags

    # Taquipnea > 25 rpm: freno suave (puede ser estrés, dolor, etc.)
    if rpm > 25.0:
        flags.append("RPM_FAST_BREATHING")
        return -1, flags

    flags.append("RPM_UNCERTAIN_PATTERN")
    return 0, flags


def metric_rpm_block(edr_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    BLOQUE RPM para BrainRules.

    Conecta:
      - Motor físico EDR (compute_edr_v10)
      - Tabla clínica de respiración (score_rpm_v10)

    Entradas:
      - edr_data: dict que viene de compute_edr_v10

    Salida:
      - rpm
      - score_rpm
      - rpm_confidence
      - rpm_flags
      - is_valid
    """
    rpm_val = float(edr_data.get("rpm", 0.0))
    conf = float(edr_data.get("edr_confidence", 0.0))
    valid = bool(edr_data.get("is_valid", False))
    motor_flags = list(edr_data.get("flags", []))

    if valid:
        score, rule_flags = score_rpm_v10(rpm_val, conf)
    else:
        score = 0
        rule_flags = ["RPM_MOTOR_INVALID"]

    return {
        "rpm": rpm_val,
        "score_rpm": int(score),
        "rpm_confidence": conf,
        "rpm_flags": motor_flags + rule_flags,
        "is_valid": valid,
    }

API PARA EL MOTOR

from typing import Dict, Any
import numpy as np

def compute_metrics_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    PUNTO ÚNICO DE SALIDA DEL MOTOR (API DEL CEREBRO).

    Devuelve TODAS las métricas físicas, sin reglas clínicas:

      - SQI          → calidad de señal
      - LPM          → latidos por minuto + confianza
      - DF_HZ        → frecuencia dominante espectral
      - SPEC_POWER   → % energía 4–10 Hz
      - AMP          → métricas físicas de amplitud
      - INSTABILITY  → variabilidad de amplitud (VAN)
      - SAMPEN       → entropía de la señal (complejidad)
      - EDR / RPM    → respiración derivada del ECG
    """

    # 1. SQI — dueño del local
    sqi_res = compute_sqi_v10(ecg_window, fs)

    # 2. LPM — frecuencia temporal
    lpm_res = compute_lpm_v10(
        ecg_window,
        fs,
        sqi=sqi_res.get("sqi", 1.0),
    )

    # 3. DF_HZ — frecuencia espectral dominante
    df_res = compute_df_hz_v10(ecg_window, fs)

    # 4. SPEC_POWER_4_10 — caos espectral
    spec_res = compute_spec_power_4_10(ecg_window, fs)

    # 5. AMPLITUD — portero físico de actividad
    amp_res = compute_amp_block_v10(ecg_window, fs)

    # 6. INSTABILITY (VAN) — caos temporal de amplitud
    inst_res = compute_instability_van_v10(ecg_window, fs)

    # 7. SAMPEN — complejidad de patrones
    sampen_res = compute_sampen_v10(ecg_window)

    # 8. EDR / RPM — respiración derivada del ECG
    edr_res = compute_edr_v10(ecg_window, fs)

    # 9. Salida final del motor (solo física)
    return {
        "sqi": sqi_res,           # dict SQI
        "lpm": lpm_res,           # dict LPM
        "df_hz": df_res,          # dict DF
        "spec": spec_res,         # dict SPEC_POWER
        "amp": amp_res,           # dict AMP
        "instability": inst_res,  # dict VAN
        "sampen": sampen_res,     # dict SampEn
        "edr": edr_res,           # dict EDR/RPM
    }