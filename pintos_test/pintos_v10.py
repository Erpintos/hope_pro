#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PINTOS V10 - Motor de Análisis ECG para DEA (CORE PHYSICS ENGINE)
=================================================================

Propósito:
    - Motor de CÁLCULO PURO de métricas físicas de ECG.
    - NO contiene reglas clínicas ni decisiones de shock.
    - API única para que el "cerebro" (BrainRules / RF / CNN) consuma métricas.

Entrada:
    - Ventana de ECG (1D, mV).
    - Frecuencia de muestreo (fs, Hz).

Salida:
    - Diccionario con bloques:
        - sqi:       calidad de señal
        - lpm:       latidos por minuto
        - df_hz:     frecuencia dominante espectral
        - spec:      % energía 4–10 Hz
        - amp:       amplitud física
        - instability: VAN (variabilidad amplitud)
        - sampen:    entropía muestral
        - edr:       respiración derivada del ECG (rpm)
        - metadata:  info auxiliar (fs, n_samples, etc.)
"""

from __future__ import annotations

import numpy as np
from typing import Dict, Any, List, Tuple, Optional


from scipy.signal import (
    find_peaks,
    welch,
    butter,
    filtfilt,
    correlate,
    hilbert,
    peak_widths,
)

try:
    from scipy.signal import spectral_flatness as _spectral_flatness
except Exception:
    _spectral_flatness = None


# ==============================================================================
# 0. HELPERS GLOBALES
# ==============================================================================

def _ensure_1d(x: Any) -> np.ndarray:
    """Convierte entrada a np.ndarray 1D float32."""
    if x is None:
        return np.array([], dtype=np.float32)
    return np.asarray(x, dtype=np.float32).ravel()


def _validate_fs(fs: float) -> bool:
    """Valida frecuencia de muestreo."""
    return fs > 0 and fs <= 10000.0

def _empty_noise_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "noise_index": 0.0,
        "hf_ratio": 0.0,
        "lf_ratio": 0.0,
        "spectral_flatness": 1.0,
        "van_index": 0.0,
        "category": "UNKNOWN",
        "is_valid": False,
        "flags": flags,
    }

def classify_df_window(df_hz: float,
                       conf: float,
                       rel_power: float,
                       flatness: float):
    """
    Clasifica la ventana DF en:
      - valid (bool)
      - df_tag (str)
    """

    # ------------------------------
    # 1) Criterio de VALIDEZ global
    #    -> Aquí relajamos bastante para no matar 100/105/ritmos raros
    # ------------------------------
    valid = True

    # DF claramente inválida si:
    if df_hz is None or np.isnan(df_hz):
        valid = False

    # Fuera de rango fisiológico/ampliado razonable
    if not (0.4 <= df_hz <= 8.0):
        valid = False

    # Espectro con potencia muy pobre en la banda dominante
    if rel_power < 0.03:
        valid = False

    # Confianza extremadamente baja
    if conf < 0.05:
        valid = False

    # Espectro casi totalmente plano (muy malo)
    if flatness > 0.95:
        valid = False

    if not valid:
        return False, "invalid"

    # ------------------------------
    # 2) Etiquetas de calidad df_tag
    # ------------------------------

    # Pico único, muy limpio (casos tipo 207 “bonitos”)
    if (conf >= 0.85 and
        rel_power >= 0.40 and
        flatness <= 0.40):
        return True, "clean_single_peak"

    # Buen patrón fisiológico: confianza alta y espectro concentrado
    if (conf >= 0.60 and
        rel_power >= 0.30 and
        flatness <= 0.60):
        return True, "physiological_clean"

    # Señal perfectamente utilizable, aunque no “premium”
    if (conf >= 0.30 and
        rel_power >= 0.15 and
        flatness <= 0.75):
        return True, "physiological_acceptable"

    # Espectro con varios picos relativamente claros, pero no agudo
    if (conf >= 0.25 and
        rel_power >= 0.10 and
        0.75 < flatness <= 0.90):
        return True, "structured_multi_peak"

    # Dudas / ruido: espectro tirando a plano y confianza baja
    if (conf < 0.25 and
        flatness > 0.80):
        return True, "noisy_or_uncertain"

    # Resto de casos: fisiológico pero flojo (lo que ahora llamamos “weak”)
    return True, "physiological_weak"

def _bandpass_filter(x: np.ndarray, fs: float,
                     low: float, high: float,
                     order: int = 4) -> np.ndarray:
    """Filtro pasa-banda Butterworth con protección de parámetros."""
    if x.size == 0 or fs <= 0:
        return x
    try:
        nyq = 0.5 * fs
        low_n = max(low / nyq, 1e-4)
        high_n = min(high / nyq, 0.999)
        if low_n >= high_n:
            return x
        b, a = butter(order, [low_n, high_n], btype="band")
        return filtfilt(b, a, x)
    except Exception:
        return x

def _energy_envelope(w: np.ndarray, fs: float, win_ms: float = 120.0) -> np.ndarray:
    """
    Envolvente de energía tipo Pan-Tompkins:
      - Banda QRS 5–20 Hz
      - Derivada
      - Cuadrado
      - Integración móvil

    Devuelve una señal suave con una "montaña" por QRS.
    """
    w = _ensure_1d(w)
    if not _validate_fs(fs) or w.size < int(1.0 * fs):
        return np.zeros_like(w, dtype=np.float32)

    # 1) Filtro pasa-banda QRS
    w_f = _bandpass_filter(w, fs, 5.0, 20.0, order=2)

    # 2) Derivada
    y1 = np.diff(w_f, prepend=w_f[0])

    # 3) Cuadrado
    y2 = y1 * y1

    # 4) Integración móvil
    win_samples = max(1, int((win_ms / 1000.0) * fs))
    kernel = np.ones(win_samples, dtype=np.float32) / float(win_samples)
    env = np.convolve(y2, kernel, mode="same")

    return env.astype(np.float32)

def _bandpass_qrs(signal: np.ndarray, fs: float,
                  lowcut: float = 5.0, highcut: float = 15.0) -> np.ndarray:
    """Filtro pasa-banda simple para resaltar QRS."""
    return _bandpass_filter(signal, fs, lowcut, highcut, order=2)

def _compute_psd_welch(x: np.ndarray, fs: float,
                       nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """PSD robusta (Welch) con fallback a FFT."""
    if x.size == 0 or fs <= 0:
        return np.array([]), np.array([])

    if nperseg is None:
        nperseg = min(len(x), int(2.0 * fs))
        nperseg = max(nperseg, 8)

    try:
        f, pxx = welch(
            x,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        return f, pxx
    except Exception:
        n = len(x)
        if n == 0:
            return np.array([]), np.array([])
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        pxx = (np.abs(np.fft.rfft(x - np.mean(x))) ** 2) / max(n, 1)
        return f, pxx


def _compute_robust_percentiles(signal: np.ndarray,
                                percentiles: List[float]) -> Dict[float, float]:
    """Calcula percentiles robustos sobre valores finitos."""
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size < 5:
        return {p: 0.0 for p in percentiles}
    try:
        vals = np.percentile(signal_clean, percentiles, method="linear")
        return dict(zip(percentiles, vals))
    except Exception:
        mean_val = float(np.mean(signal_clean)) if signal_clean.size > 0 else 0.0
        return {p: mean_val for p in percentiles}


def _compute_rms_amplitude(signal: np.ndarray,
                           center_method: str = "median") -> float:
    """Amplitud RMS tras centrar."""
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size == 0:
        return 0.0
    if center_method == "median":
        centered = signal_clean - np.median(signal_clean)
    elif center_method == "mean":
        centered = signal_clean - np.mean(signal_clean)
    else:
        centered = signal_clean
    return float(np.sqrt(np.mean(centered ** 2)))


def _is_valid_lpm(lpm: float) -> bool:
    return 10.0 <= lpm <= 300.0


# ---- salidas vacías ----

def _empty_spec_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "spec_power_4_10": 0.0,
        "band_power_total": 0.0,
        "band_power_fv": 0.0,
        "is_valid_spec": False,
        "flags": flags,
    }


def _empty_amp_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "amp_ptp_mv": 0.0,
        "amp_iqr_mv": 0.0,
        "amp_rms_mv": 0.0,
        "amp_median_mv": 0.0,
        "percentiles_raw": {},
        "is_valid": False,
        "flags": flags,
        "n_samples": 0,
        "window_duration_sec": 0.0,
    }


def _empty_inst_output(flags: List[str], segment_duration_sec: float) -> Dict[str, Any]:
    return {
        "van_index": 0.0,
        "mean_segment_amp_mv": 0.0,
        "std_segment_amp_mv": 0.0,
        "segment_count": 0,
        "segment_duration_sec": segment_duration_sec,
        "is_valid": False,
        "flags": flags,
    }


def _empty_sampen_output(flags: List[str], m: int, r_factor: float) -> Dict[str, Any]:
    return {
        "sampen": 0.0,
        "m": m,
        "r": r_factor,
        "n_points": 0,
        "sigma_input_mv": 0.0,
        "norm_method": "median_zscore",
        "matches_m": 0,
        "matches_m1": 0,
        "is_valid": False,
        "flags": flags,
    }


def _empty_edr_output(flags: List[str]) -> Dict[str, Any]:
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


def _empty_df_output(flags: List[str]) -> Dict[str, Any]:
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
    }


# ==============================================================================
# 1. SQI v2 – Espectral + Morfológico (SFM + s_QRS + Kurtosis)
# ==============================================================================

def _empty_sqi(flags):
    return {
        "sqi": 0.0,
        "sqi_struct": 0.0,
        "sqi_struct_raw": 0.0,
        "sqi_spec": 0.0,
        "sqi_morph": 0.0,
        "k_sqi": 0.0,
        "p_ecg_ratio_4_30": 0.0,
        "p_ecg_ratio_5_15": 0.0,
        "spectral_flatness": 1.0,
        "hf_ratio": 0.0,
        "lf_ratio": 0.0,
        "clipping_pct": 0.0,
        "kurtosis": 3.0,
        "n_qrs": 0,
        "is_valid": False,
        "flags": flags,
    }


def compute_sqi_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    SQI v2 – Espectral + Morfológico (ECG 4–30 Hz + Kurtosis)
    NO incluye aún penalización por ruido (NoiseIndex).
    Esa penalización se aplica en compute_metrics_v10.
    """

    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("SQI_INVALID_FS")
        return _empty_sqi(flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs):
        flags.append("SQI_SHORT_WINDOW")
        return _empty_sqi(flags)

    # -----------------------------
    # 1) CENTRADO Y AMPLITUD
    # -----------------------------
    w_centered = w - np.median(w)
    std = float(np.std(w_centered))

    AMP_MIN = 0.02
    AMP_MAX = 3.0

    if std < AMP_MIN or std > AMP_MAX:
        flags.append("SQI_BAD_AMPLITUDE")

    # -----------------------------
    # 2) CLIPPING
    # -----------------------------
    max_abs = float(np.max(np.abs(w_centered)) + 1e-9)
    clipped = int(np.sum(np.abs(w_centered) > 0.95 * max_abs))
    clipping_pct = clipped / float(w_centered.size)

    if clipping_pct > 0.10:
        flags.append("SQI_HEAVY_CLIPPING")

    # -----------------------------
    # 3) ESPECTRO (WELCH) PARA SQI_ESPECTRAL
    # -----------------------------
    from scipy.signal import welch

    f, Pxx = welch(
        w_centered,
        fs=fs,
        nperseg=min(len(w_centered), int(2 * fs)),
        noverlap=int(fs),
        scaling="density",
    )

    Pxx = np.asarray(Pxx, dtype=np.float64)
    total_power = float(np.sum(Pxx) + 1e-12)

    band_ecg_5_15 = (f >= 5.0) & (f <= 15.0)
    band_hf = (f >= 40.0) & (f <= min(100.0, fs / 2.0 - 1.0))
    band_lf = (f >= 0.0) & (f < 0.5)

    p_ecg = float(np.sum(Pxx[band_ecg_5_15]))
    p_hf = float(np.sum(Pxx[band_hf]))
    p_lf = float(np.sum(Pxx[band_lf]))

    p_ecg_ratio_5_15 = p_ecg / total_power
    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    # -----------------------------
    # 4) SPECTRAL FLATNESS (SFM)
    # -----------------------------
    P_safe = Pxx + 1e-20
    spectral_flatness = float(
        np.exp(np.mean(np.log(P_safe))) / np.mean(P_safe)
    )

    # -----------------------------
    # 5) SQI ESPECTRAL
    # -----------------------------
    sqi_spec = p_ecg_ratio_5_15 * (1.0 - hf_ratio)
    sqi_spec = float(np.clip(sqi_spec / 0.5, 0.0, 1.0))

    # Penalización por ruido blanco
    if spectral_flatness > 0.7:
        sqi_spec *= 0.3
        flags.append("SQI_WHITE_NOISE_STRONG")
    elif spectral_flatness > 0.6:
        sqi_spec *= 0.6
        flags.append("SQI_WHITE_NOISE_MODERATE")

    # Penalización por ruido HF más suave
    if hf_ratio > 0.25:
        sqi_spec *= 0.4
        flags.append("SQI_HF_NOISE_STRONG")
    elif hf_ratio > 0.15:
        sqi_spec *= 0.7
        flags.append("SQI_HF_NOISE_MODERATE")

    # Deriva LF
    if lf_ratio > 0.20:
        sqi_spec *= 0.6
        flags.append("SQI_LF_DRIFT")

    sqi_spec = float(np.clip(sqi_spec, 0.0, 1.0))

    # -----------------------------
    # 6) BLOQUE MORFOLÓGICO ESPECTRAL + KURTOSIS
    # -----------------------------
    sqi_morph, k_sqi, K, n_qrs, p_ecg_ratio_4_30 = _compute_morphological_sqi_v2(
        w_centered, fs
    )

    # SQI_struct bruto (SIN ruido): estructura cardiaca pura
    sqi_struct_raw = float(
        np.sqrt((sqi_morph ** 2) * max(k_sqi, 1e-6))
    )
    sqi_struct_raw = float(np.clip(sqi_struct_raw, 0.0, 1.0))

    # De momento, SQI_struct = SQI_struct_raw (la penalización por ruido
    # se aplica luego en compute_metrics_v10)
    sqi_struct = sqi_struct_raw

    # -----------------------------
    # 7) SQI PERIÓDICO SIMPLE
    # -----------------------------
    # Sin detección de QRS aquí: dejamos un valor neutro alto
    sqi_per = 0.8

    # -----------------------------
    # 8) FUSIÓN GEOMÉTRICA PARA SQI_total
    # -----------------------------
    # Pesos: estructura (morph+K) manda, luego espectro, luego periodicidad
    alpha, beta, gamma = 0.6, 0.3, 0.1
    s = alpha + beta + gamma
    alpha /= s
    beta /= s
    gamma /= s

    comps = np.array([
        max(sqi_struct_raw, 1e-6),
        max(sqi_spec, 1e-6),
        max(sqi_per, 1e-6),
    ])

    exps = np.array([alpha, beta, gamma])
    sqi_total = float(np.exp(np.sum(exps * np.log(comps))))
    sqi_total = float(np.clip(sqi_total, 0.0, 1.0))

    # -----------------------------
    # 9) VETOS DUROS (SIN RUIDO AÚN)
    # -----------------------------
    is_valid = True

    if std < AMP_MIN or std > AMP_MAX:
        is_valid = False
        flags.append("SQI_AMPLITUDE_VETO")

    if clipping_pct > 0.15:
        is_valid = False
        flags.append("SQI_CLIPPING_VETO")

    # Ruido blanco extremo con poca estructura
    if spectral_flatness > 0.75 and sqi_struct_raw < 0.2:
        is_valid = False
        flags.append("SQI_WHITE_NOISE_VETO")

    return {
        "sqi": float(sqi_total),          # SQI_total (sin ruido explícito)
        "sqi_struct": float(sqi_struct),  # se sobrescribe luego con penalización
        "sqi_struct_raw": float(sqi_struct_raw),
        "sqi_spec": float(sqi_spec),
        "sqi_morph": float(sqi_morph),
        "k_sqi": float(k_sqi),
        "p_ecg_ratio_4_30": float(p_ecg_ratio_4_30),
        "p_ecg_ratio_5_15": float(p_ecg_ratio_5_15),
        "spectral_flatness": float(spectral_flatness),
        "hf_ratio": float(hf_ratio),
        "lf_ratio": float(lf_ratio),
        "clipping_pct": float(clipping_pct),
        "kurtosis": float(K),
        "n_qrs": int(n_qrs),
        "is_valid": bool(is_valid),
        "flags": flags,
    }

def _compute_morphological_sqi_v2(
    w_centered: np.ndarray,
    fs: float,
) -> Tuple[float, float, float, int, float]:
    """
    Bloque morfológico-espectral simplificado (sin detección de QRS):
      - sqi_morph: cuánto de la energía está en banda ECG (4-30 Hz)
      - k_sqi: qué tan impulsiva es la señal (kurtosis)
      - K: kurtosis bruta
      - n_qrs: 0 (no contamos picos aquí)
      - p_ecg_ratio: ratio de energía en 4-30 Hz

    Esto nos da una 'estructura cardiaca pura' estable:
      sqi_struct_raw = sqrt(sqi_morph^2 * k_sqi)
    """

    n = w_centered.size
    if n < int(0.5 * fs):
        # Ventana demasiado corta
        return 0.0, 0.0, 3.0, 0, 0.0

    # -----------------------------
    # 1) KURTOSIS TEMPORAL
    # -----------------------------
    std = float(np.std(w_centered))
    if std > 0.0:
        z = (w_centered - float(np.mean(w_centered))) / std
        K = float(np.mean(z ** 4))
    else:
        K = 3.0

    # Mapeo de K → k_sqi más EXIGENTE
    #   K <= 3   → 0.0 (ruido gaussiano)
    #   K >= 9   → 1.0 (muy impulsivo, QRS fuertes)
    if K <= 3.0:
        k_sqi = 0.0
    elif K >= 11.0:
        k_sqi = 1.0
    else:
        k_sqi = (K - 3.0) / (11.0 - 3.0)

    k_sqi = float(np.clip(k_sqi, 0.0, 1.0))

    # -----------------------------
    # 2) ENERGÍA EN BANDA ECG (4–30 Hz)
    # -----------------------------
    from scipy.signal import welch

    try:
        f, Pxx = welch(
            w_centered,
            fs=fs,
            nperseg=min(n, int(2 * fs)),
            noverlap=int(fs),
            scaling="density",
        )
    except Exception:
        return 0.0, 0.0, K, 0, 0.0

    Pxx = np.asarray(Pxx, dtype=np.float64)
    if Pxx.size == 0:
        return 0.0, 0.0, K, 0, 0.0

    total_power = float(np.sum(Pxx) + 1e-12)
    band_ecg = (f >= 4.0) & (f <= 30.0)
    p_ecg = float(np.sum(Pxx[band_ecg]))
    p_ecg_ratio = p_ecg / total_power

    # Mapeo p_ecg_ratio → sqi_morph más EXIGENTE:
    #   <= 0.10 → 0.0 (poca energía cardiaca)
    #   >= 0.50 → 1.0 (mucha energía en 4–30 Hz)
    if p_ecg_ratio <= 0.10:
        sqi_morph = 0.0
    elif p_ecg_ratio >= 0.50:
        sqi_morph = 1.0
    else:
        sqi_morph = (p_ecg_ratio - 0.10) / (0.50 - 0.10)

    sqi_morph = float(np.clip(sqi_morph, 0.0, 1.0))

    # No contamos QRS aquí: lo dejamos a 0
    n_qrs = 0

    # Añade debug en _compute_morphological_sqi_v2:
    print(f"DEBUG: p_ecg_ratio={p_ecg_ratio:.3f}, K={K:.2f}, "
      f"sqi_morph={sqi_morph:.3f}, k_sqi={k_sqi:.3f}")

    return sqi_morph, k_sqi, K, n_qrs, p_ecg_ratio

# ----------------------------------------------------------------------
# NOISE INDEX V10 – ÍNDICE DE RUIDO GLOBAL (0–1)
# ----------------------------------------------------------------------

def compute_noise_index_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    Índice de ruido global (0–1), independiente del SQI.

    Usa:
      - HF_ratio: energía 40–100 Hz / total      → ruido muscular
      - LF_ratio: energía 0–0.5 Hz / total      → deriva / movimiento lento
      - spectral_flatness (SFM)                 → ruido blanco / espectro plano
      - van_index: variación de amplitud entre segmentos (movimiento/RCP)

    NoiseIndex ≈ combinación ponderada + compresión no lineal:
        raw = 0.35 * HF_norm +
              0.35 * SFM_norm +
              0.20 * VAN_norm +
              0.10 * LF_norm

        noise_index = sqrt(raw)   # estira valores bajos
    """

    flags: List[str] = []

    # Validación básica
    if not _validate_fs(fs):
        flags.append("NOISE_INVALID_FS")
        return _empty_noise_output(flags)

    w = _ensure_1d(ecg_window)
    n = w.size

    if n == 0:
        flags.append("NOISE_EMPTY_SIGNAL")
        return _empty_noise_output(flags)

    if n < int(1.0 * fs):  # al menos 1 s de ventana
        flags.append("NOISE_SHORT_WINDOW")
        return _empty_noise_output(flags)

    # -----------------------------
    # 1) CENTRADO
    # -----------------------------
    w_centered = w - np.median(w)

    # -----------------------------
    # 2) ESPECTRO (WELCH)
    # -----------------------------
    try:
        f, Pxx = welch(
            w_centered,
            fs=fs,
            nperseg=min(n, int(2 * fs)),
            noverlap=int(fs),
            scaling="density",
        )
    except Exception:
        flags.append("NOISE_WELCH_ERROR")
        return _empty_noise_output(flags)

    Pxx = np.asarray(Pxx, dtype=np.float64)
    if Pxx.size == 0 or f.size == 0:
        flags.append("NOISE_EMPTY_SPECTRUM")
        return _empty_noise_output(flags)

    total_power = float(np.sum(Pxx) + 1e-12)

    # Bandas
    band_hf = (f >= 40.0) & (f <= min(100.0, fs / 2.0 - 1.0))
    band_lf = (f >= 0.0) & (f < 0.5)

    p_hf = float(np.sum(Pxx[band_hf]))
    p_lf = float(np.sum(Pxx[band_lf]))

    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    # -----------------------------
    # 3) SPECTRAL FLATNESS (SFM)
    # -----------------------------
    P_safe = Pxx + 1e-20
    arithmetic_mean = float(np.mean(P_safe))
    geometric_mean = float(np.exp(np.mean(np.log(P_safe))))
    spectral_flatness = float(geometric_mean / (arithmetic_mean + 1e-20))
    # 0 → muy estructurado, 1 → muy plano (ruido blanco)

    # -----------------------------
    # 4) VAN INDEX (variación amplitud entre segmentos)
    # -----------------------------
    seg_len = int(0.5 * fs)  # segmentos de 0.5 s
    if seg_len > 0 and n >= seg_len * 3:
        n_segs = n // seg_len
        seg_rms = []
        for i in range(n_segs):
            seg = w_centered[i * seg_len:(i + 1) * seg_len]
            if seg.size > 0:
                rms = float(np.sqrt(np.mean(seg ** 2)))
                seg_rms.append(rms)
        seg_rms = np.asarray(seg_rms, dtype=np.float64)
        if seg_rms.size >= 2:
            mean_rms = float(np.mean(seg_rms) + 1e-12)
            std_rms = float(np.std(seg_rms))
            van_index = float(np.clip(std_rms / mean_rms, 0.0, 3.0)) / 3.0
        else:
            van_index = 0.0
    else:
        van_index = 0.0

    # -----------------------------
    # 5) NORMALIZACIONES (0–1) – MUCHO MÁS AGRESIVAS
    # -----------------------------
    # HF: que a partir de ~0.05 ya empiece a dispararse
    hf_norm = float(np.clip(hf_ratio / 0.15, 0.0, 1.0))

    # LF: deriva importante ya a partir de ~0.10
    lf_norm = float(np.clip(lf_ratio / 0.10, 0.0, 1.0))

    # SFM: mapear [0.2, 1.0] → [0, 1]
    sfm_norm = float(np.clip((spectral_flatness - 0.20) / 0.80, 0.0, 1.0))

    # VAN ya está más o menos en 0–1
    van_norm = float(np.clip(van_index, 0.0, 1.0))

    # -----------------------------
    # 6) FUSIÓN EN NOISE INDEX (lineal + sqrt)
    # -----------------------------
    noise_raw = (
        0.35 * hf_norm +
        0.35 * sfm_norm +
        0.20 * van_norm +
        0.10 * lf_norm
    )

    noise_raw = float(np.clip(noise_raw, 0.0, 1.0))

    # Compresión no lineal para separar pequeños valores
    noise_index = float(np.sqrt(noise_raw))

    # -----------------------------
    # 7) CATEGORIZACIÓN
    # -----------------------------
    if noise_index < 0.30:
        category = "LOW"
    elif noise_index < 0.50:
        category = "MEDIUM"
    elif noise_index < 0.70:
        category = "HIGH"
    else:
        category = "EXTREME"

    is_valid = True

    return {
        "noise_index": noise_index,
        "hf_ratio": float(hf_ratio),
        "lf_ratio": float(lf_ratio),
        "spectral_flatness": float(spectral_flatness),
        "van_index": float(van_index),
        "category": category,
        "is_valid": bool(is_valid),
        "flags": flags,
    }

# ==============================================================================
# 2. LPM
# ==============================================================================

def _estimate_lpm_rr_from_ecg(w: np.ndarray, fs: float):
    """
    Detector RR robusto V10
    - Basado en envolvente adaptativa
    - Umbral automático
    - Filtro QRS dedicado
    - Fallback por señal cuadrada
    """

    w = _ensure_1d(w)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0, [], []

    # -------------------------------------------------
    # 1. Filtro QRS (5–15 Hz)
    # -------------------------------------------------
    w_filt = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

    # -------------------------------------------------
    # 2. Envolvente
    # -------------------------------------------------
    envelope = np.abs(w_filt)
    envelope_smooth = _lowpass_filter(envelope, fs, fc=8.0, order=4)

    # -------------------------------------------------
    # 3. Umbral adaptativo
    # -------------------------------------------------
    thresh = np.median(envelope_smooth) + 0.6 * np.std(envelope_smooth)

    # Mínimo 200 ms entre latidos (300 LPM máx)
    min_samples = int(0.2 * fs)

    peaks, _ = find_peaks(
        envelope_smooth,
        height=thresh,
        distance=min_samples
    )

    # -------------------------------------------------
    # 4. Fallback si hay pocos picos
    # -------------------------------------------------
    if len(peaks) < 3:
        w_sq = w_filt ** 2
        w_sq_smooth = _lowpass_filter(w_sq, fs, fc=8.0, order=4)

        thresh2 = np.median(w_sq_smooth) + 0.3 * np.std(w_sq_smooth)

        peaks, _ = find_peaks(
            w_sq_smooth,
            height=thresh2,
            distance=min_samples
        )

    # -------------------------------------------------
    # 5. Cálculo de RR
    # -------------------------------------------------
    if len(peaks) < 2:
        return 0.0, [], []

    rr_ms = np.diff(peaks) / fs * 1000.0

    # Filtro fisiológico RR (40–240 LPM)
    valid_mask = (rr_ms > 250.0) & (rr_ms < 1500.0)
    rr_valid = rr_ms[valid_mask]

    if rr_valid.size < 2:
        return 0.0, rr_ms.tolist(), []

    lpm = 60000.0 / float(np.mean(rr_valid))

    if not _is_valid_lpm(lpm):
        return 0.0, rr_ms.tolist(), rr_valid.tolist()

    return float(lpm), rr_ms.tolist(), rr_valid.tolist()

def _estimate_lpm_acf(ecg_window: np.ndarray, fs: float) -> float:
    """
    Estimación de LPM a partir de autocorrelación de la envolvente de energía.

    - En vez de usar la señal cruda, usamos la envolvente (energía QRS).
    - Buscamos el lag dominante en [0.2, 2.0] s.
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    # Envolvente de energía (misma que usamos para RR)
    env = _energy_envelope(w, fs, win_ms=120.0)
    if env.size == 0:
        return 0.0

    env_c = env - np.mean(env)
    std = np.std(env_c)
    env_n = env_c / std if std > 0 else env_c

    try:
        acf = correlate(env_n, env_n, mode="full")
        acf = acf[acf.size // 2:]
    except Exception:
        return 0.0

    lags = np.arange(acf.size, dtype=np.float32) / float(fs)
    # Periodos entre 0.2 y 2.0 s (30–300 lpm)
    mask = (lags >= 0.2) & (lags <= 2.0)
    if not np.any(mask):
        return 0.0

    acf_seg = acf[mask]
    if acf_seg.size == 0:
        return 0.0

    # ignoramos el primer punto para evitar el lag≈0
    acf_seg[0] = 0.0
    idx_max = int(np.argmax(acf_seg))
    tau = float(lags[mask][idx_max])
    if tau <= 0.0:
        return 0.0

    lpm = 60.0 / tau
    return float(lpm) if _is_valid_lpm(lpm) else 0.0


def _estimate_lpm_hilbert_fixed(ecg_window: np.ndarray, fs: float) -> float:
    """
    Hilbert CORREGIDO para ECG:
    - Filtra banda QRS (5–15 Hz)
    - Calcula envolvente y la suaviza
    - Aplica Hilbert sobre la envolvente
    - Extrae frecuencia instantánea robusta en banda cardíaca (0.5–3.5 Hz)
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    try:
        # 1) Filtro pasa-banda QRS
        w_f = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

        # 2) Envolvente + suavizado
        envelope = np.abs(w_f)
        envelope_smooth = _lowpass_filter(envelope, fs, fc=4.0, order=4)

        # 3) Hilbert sobre la envolvente suavizada
        analytic = hilbert(envelope_smooth)
        phase = np.unwrap(np.angle(analytic))

        # 4) Derivada de fase → frecuencia instantánea
        dphase = np.diff(phase)
        inst_freq_hz = (fs / (2.0 * np.pi)) * dphase

        # 5) Máscara fisiológica (0.5–3.5 Hz = 30–210 LPM)
        mask = (inst_freq_hz > 0.5) & (inst_freq_hz < 3.5)
        inst_freq_valid = inst_freq_hz[mask]
        if inst_freq_valid.size < 10:
            return 0.0

        # 6) Filtro IQR (quita extremos)
        q25 = np.percentile(inst_freq_valid, 25)
        q75 = np.percentile(inst_freq_valid, 75)
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr

        inst_freq_clean = inst_freq_valid[(inst_freq_valid >= lower) & (inst_freq_valid <= upper)]
        if inst_freq_clean.size == 0:
            return 0.0

        # 7) Frecuencia dominante = mediana robusta
        f_median = float(np.median(inst_freq_clean))
        lpm = 60.0 * f_median

    except Exception:
        return 0.0

    return float(lpm) if _is_valid_lpm(lpm) else 0.0

def _estimate_lpm_envelope_spectral(ecg_window: np.ndarray, fs: float) -> float:
    """
    Alternativa: espectro de la envolvente del QRS
    - Más robusto cuando Hilbert se vuelve loco
    """
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0

    # 1. Filtrar banda QRS
    w_f = _bandpass_filter(w, fs, 5.0, 15.0, order=4)

    # 2. Envolvente
    envelope = np.abs(w_f)
    envelope_smooth = _lowpass_filter(envelope, fs, fc=4.0, order=4)

    try:
        from scipy.signal import welch

        f, Pxx = welch(envelope_smooth, fs,
                       nperseg=min(len(envelope_smooth), int(fs * 4)))

        # 3. Banda cardíaca real (0.5–3.5 Hz)
        mask = (f >= 0.5) & (f <= 3.5)
        if not np.any(mask):
            return 0.0

        f_cardiac = f[mask]
        Pxx_cardiac = Pxx[mask]

        peak_idx = int(np.argmax(Pxx_cardiac))
        f_peak = float(f_cardiac[peak_idx])

        # Pico mínimo significativo
        if 0 < peak_idx < len(Pxx_cardiac) - 1:
            peak_power = Pxx_cardiac[peak_idx]
            avg_surround = 0.5 * (Pxx_cardiac[peak_idx - 1] + Pxx_cardiac[peak_idx + 1])
            if peak_power < 1.5 * avg_surround:
                return 0.0

        lpm = 60.0 * f_peak

    except Exception:
        return 0.0

    return float(lpm) if _is_valid_lpm(lpm) else 0.0

def _estimate_lpm_rr_from_ecg(w: np.ndarray, fs: float):
    w = _ensure_1d(w)
    if not _validate_fs(fs) or w.size < int(2 * fs):
        return 0.0, [], [], []

    w_filt = _bandpass_filter(w, fs, 5.0, 15.0, order=4)
    envelope = np.abs(w_filt)
    envelope_smooth = _lowpass_filter(envelope, fs, fc=8.0, order=4)

    thresh = np.median(envelope_smooth) + 0.6 * np.std(envelope_smooth)
    min_samples = int(0.2 * fs)

    peaks, _ = find_peaks(envelope_smooth, height=thresh, distance=min_samples)

    if len(peaks) < 3:
        w_sq = w_filt ** 2
        w_sq_smooth = _lowpass_filter(w_sq, fs, fc=8.0, order=4)
        thresh2 = np.median(w_sq_smooth) + 0.3 * np.std(w_sq_smooth)
        peaks, _ = find_peaks(w_sq_smooth, height=thresh2, distance=min_samples)

    peaks = [int(p) for p in np.asarray(peaks).tolist()]
    peaks = [p for p in peaks if 0 <= p < w.size]

    if len(peaks) < 2:
        return 0.0, peaks, [], []

    rr_ms = np.diff(peaks) / fs * 1000.0
    rr_ms_all = rr_ms.tolist()

    valid_mask = (rr_ms > 250.0) & (rr_ms < 1500.0)
    rr_valid = rr_ms[valid_mask]

    if rr_valid.size < 2:
        return 0.0, peaks, rr_ms_all, []

    lpm = 60000.0 / float(np.mean(rr_valid))

    if not _is_valid_lpm(lpm):
        return 0.0, peaks, rr_ms_all, rr_valid.tolist()

    return float(lpm), peaks, rr_ms_all, rr_valid.tolist()


def _estimate_lpm_wavelet(ecg_window: np.ndarray, fs: float) -> float:
    """
    Versión simplificada para entornos sin scipy.signal.cwt.
    Devuelve 0.0 para indicar que no hay estimación wavelet.
    """
    return 0.0
    try:
        min_scale = max(1, int(fs / 20.0))
        max_scale = min(100, int(fs / 0.5))
        if min_scale >= max_scale:
            return 0.0
        widths = np.arange(min_scale, max_scale, 2)
        if widths.size == 0:
            return 0.0
        cwt_matrix = cwt(w, morlet2, widths)
        power = np.sum(np.abs(cwt_matrix) ** 2, axis=1)
        if power.size == 0:
            return 0.0
        dom_idx = int(np.argmax(power))
        dom_width = float(widths[dom_idx])
        freq = fs / (2.0 * np.pi * dom_width)
        lpm = 60.0 * freq
        return float(lpm) if _is_valid_lpm(lpm) else 0.0
    except Exception:
        return 0.0


def _should_activate_wavelet(lpm_rr: float, lpm_acf: float,
                             lpm_hilb: float, conf: float,
                             sqi: Optional[float]) -> bool:
    """En este entorno desactivamos el modo wavelet."""
    return False

    if conf < 0.2:
        return True
    if sqi is not None and sqi < 0.2:
        return True
    vals = [v for v in [lpm_rr, lpm_acf, lpm_hilb] if _is_valid_lpm(v)]
    if len(vals) >= 2:
        m = np.mean(vals)
        if m > 0:
            cv = np.std(vals) / m
            if cv > 0.4:
                return True
    return False


def _fuse_lpm_and_confidence(lpm_rr: float, lpm_acf: float,
                             lpm_hilb: float, lpm_wavelet: float = 0.0,
                             rescue_mode: bool = False) -> Tuple[float, float]:
    """
    Fusión robusta de LPM:
      1) Detecta y corrige posibles dobles conteos (RR vs ACF).
      2) Elimina outliers (Hilbert loco, etc.) por coherencia relativa.
      3) Calcula confianza a partir de la dispersión relativa.
    """
    # -------------------------------
    # 0. Definir valores válidos base
    # -------------------------------
    methods_raw = {
        "rr":      float(lpm_rr),
        "acf":     float(lpm_acf),
        "hilbert": float(lpm_hilb),
    }
    if rescue_mode:
        methods_raw["wavelet"] = float(lpm_wavelet)

    # función de validez fisiológica simple
    def _valid(v: float) -> bool:
        return np.isfinite(v) and (20.0 <= v <= 300.0)

    # -------------------------------
    # 1. Doble conteo (RR vs ACF)
    # -------------------------------
    rr_valid = _valid(methods_raw["rr"])
    acf_valid = _valid(methods_raw["acf"])

    if rr_valid and acf_valid:
        rr_v = methods_raw["rr"]
        acf_v = methods_raw["acf"]

        # ratio entre ambos
        big = max(rr_v, acf_v)
        small = min(rr_v, acf_v)
        ratio = big / small if small > 0 else 1.0

        # Heurística de "doble conteo":
        #   - uno claramente mayor (>1.4×)
        #   - el pequeño en rango plausible (40–150)
        if (ratio > 1.4) and (ratio < 2.6) and (40.0 <= small <= 150.0):
            # asumimos que el pequeño es el bueno -> descartamos el grande
            if rr_v > acf_v:
                methods_raw["rr"] = 0.0  # forzamos inválido
            else:
                methods_raw["acf"] = 0.0  # forzamos inválido

    # -------------------------------
    # 2. Selección de "inliers"
    # -------------------------------
    vals_valid = []
    names_valid = []
    for name, v in methods_raw.items():
        if _valid(v):
            names_valid.append(name)
            vals_valid.append(v)

    if not vals_valid:
        return 0.0, 0.0

    vals_arr = np.asarray(vals_valid, dtype=np.float32)

    # si solo hay un método válido, no hay fusión real
    if vals_arr.size == 1:
        lpm_fused = float(vals_arr[0])
        conf = 0.5  # confianza media por solo una fuente
        return lpm_fused, conf

    # mediana como referencia robusta
    med = float(np.median(vals_arr))
    if med <= 0:
        return 0.0, 0.0

    # desviación relativa respecto a la mediana
    rel_dev = np.abs(vals_arr - med) / med

    # inliers = métodos dentro de ±25% de la mediana
    inlier_mask = rel_dev <= 0.25
    if not np.any(inlier_mask):
        # si nadie entra, usamos todos igualmente (caso raro)
        inlier_mask = np.ones_like(rel_dev, dtype=bool)

    vals_in = vals_arr[inlier_mask]
    names_in = [n for n, m in zip(names_valid, inlier_mask) if m]

    # -------------------------------
    # 3. Pesos según método (solo inliers)
    # -------------------------------
    base_weights = {
        "rr": 0.50,
        "acf": 0.35,
        "hilbert": 0.15,
        "wavelet": 0.40,
    }

    ws = []
    for n in names_in:
        ws.append(base_weights.get(n, 0.20))

    ws_arr = np.asarray(ws, dtype=np.float32)
    if np.sum(ws_arr) > 0:
        ws_arr /= np.sum(ws_arr)
    else:
        ws_arr = np.ones_like(ws_arr) / len(ws_arr)

    lpm_fused = float(np.sum(vals_in * ws_arr))

    # -------------------------------
    # 4. Confianza basada en dispersión
    # -------------------------------
    if lpm_fused > 0:
        diff_rel = np.abs(vals_in - lpm_fused) / lpm_fused
        cv = float(np.sum(diff_rel * ws_arr))
        conf = 1.0 / (1.0 + 2.0 * cv)
    else:
        conf = 0.0

    # más métodos coherentes → un poco más de confianza
    m_factor = min(len(vals_in), 3) / 3.0  # 1 método -> 0.33, 3+ -> 1.0
    conf *= m_factor

    conf = float(np.clip(conf, 0.0, 1.0))
    return lpm_fused, conf

def compute_lpm_v10(ecg_window: np.ndarray, fs: float,
                    sqi: Optional[float] = None) -> Dict[str, Any]:
    flags: List[str] = []

    # -------------------------------------------------------------------------
    # Constantes de ajuste fino
    # -------------------------------------------------------------------------
    HILBERT_LOW_HR_THRESH = 70.0           # <70 LPM → Hilbert fuera de la fusión
    ACF_INCOHERENCE_DIFF_REL = 0.45        # >45% de diferencia RR vs ACF → ACF outlier

    # -------------------------------------------------------------------------
    # Validación básica de fs y ventana
    # -------------------------------------------------------------------------
    if not _validate_fs(fs):
        flags.append("LPM_INVALID_FS")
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
            "is_valid": False,
            "flags": flags,
        }

    w = _ensure_1d(ecg_window)
    if w.size < int(2 * fs):
        flags.append("LPM_SHORT_WINDOW")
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
            "is_valid": False,
            "flags": flags,
        }

    # -------------------------------------------------------------------------
    # Estimadores individuales
    # -------------------------------------------------------------------------
    lpm_rr, peaks_indices, rr_ms_all, rr_ms_valid = _estimate_lpm_rr_from_ecg(w, fs)
    lpm_acf = _estimate_lpm_acf(w, fs)

    # Hilbert "nuevo": primero envolvente+Hilbert, luego fallback espectral si se dispara
    lpm_hilb_raw = _estimate_lpm_hilbert_fixed(w, fs)
    if (not _is_valid_lpm(lpm_hilb_raw)) or (lpm_hilb_raw < 30.0) or (lpm_hilb_raw > 200.0):
        lpm_hilb_raw = _estimate_lpm_envelope_spectral(w, fs)

    # Si aun así es absurdo, lo dejamos solo para logging
    if (not _is_valid_lpm(lpm_hilb_raw)) or (lpm_hilb_raw < 20.0) or (lpm_hilb_raw > 220.0):
        lpm_hilb_raw = 0.0

    lpm_hilb = float(lpm_hilb_raw)

    # -------------------------------------------------------------------------
    # Test de dobles conteos: LPM_RR ≈ 2 × LPM_ACF
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_rr) and _is_valid_lpm(lpm_acf) and lpm_rr > 130.0:
        ratio = lpm_rr / lpm_acf if lpm_acf > 0 else np.inf
        if 1.7 < ratio < 2.3 and 60.0 <= lpm_acf <= 120.0:
            flags.append("LPM_DOUBLE_COUNT_CORRECTED")
            lpm_rr = 0.0

    # -------------------------------------------------------------------------
    # NUEVO: invalidar ACF cuando es incoherente con RR (ACF << RR)
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_rr) and _is_valid_lpm(lpm_acf):
        diff_rel_rr_acf = abs(lpm_rr - lpm_acf) / max(min(lpm_rr, lpm_acf), 1e-6)
        # Nos preocupan sobre todo los casos ACF muy por debajo de RR
        if (diff_rel_rr_acf > ACF_INCOHERENCE_DIFF_REL) and (lpm_acf < lpm_rr):
            flags.append("LPM_ACF_OUTLIER_VS_RR")
            lpm_acf = 0.0

    # -------------------------------------------------------------------------
    # Fusión CORE (RR + ACF) SIN Hilbert
    # -------------------------------------------------------------------------
    lpm_wave = 0.0
    rescue_mode = False

    lpm_core, conf_core = _fuse_lpm_and_confidence(
        lpm_rr, lpm_acf, 0.0, lpm_wavelet=0.0, rescue_mode=False
    )

    lpm_hilb_for_fusion = 0.0

    # -------------------------------------------------------------------------
    # NUEVO: Hilbert fuera de fusión en ritmos bajos (LPM_core < 70)
    #  - Se sigue calculando y logueando, pero no entra en la mezcla
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_core) and (lpm_core < HILBERT_LOW_HR_THRESH):
        # Solo informativo, para traza
        flags.append("LPM_HILB_DISABLED_LOW_HR")
        # lpm_hilb_for_fusion se queda en 0.0
    else:
        # Coherencia Hilbert vs núcleo (RR+ACF)
        #  - Solo entra en la fusión si está cerca del core
        if _is_valid_lpm(lpm_core) and _is_valid_lpm(lpm_hilb):
            diff_rel_hilb_core = abs(lpm_hilb - lpm_core) / max(lpm_core, 1e-6)
            if diff_rel_hilb_core <= 0.25:   # ≤ 25% de diferencia → confiable
                lpm_hilb_for_fusion = lpm_hilb
            else:
                flags.append("LPM_HILB_OUTLIER")

    # -------------------------------------------------------------------------
    # Fusión FINAL (RR + ACF [+ Hilbert si es coherente y HR no es bajo])
    # -------------------------------------------------------------------------
    lpm_fused, conf_final = _fuse_lpm_and_confidence(
        lpm_rr, lpm_acf, lpm_hilb_for_fusion, lpm_wavelet=0.0, rescue_mode=rescue_mode
    )

    # -------------------------------------------------------------------------
    # Métrica de variabilidad RR (% CV)
    # -------------------------------------------------------------------------
    n_beats = len(rr_ms_valid) + 1 if len(rr_ms_valid) > 0 else 0
    rr_cv = 0.0
    if len(rr_ms_valid) >= 3:
        mean_rr = np.mean(rr_ms_valid)
        if mean_rr > 0:
            rr_cv = float(np.std(rr_ms_valid) / mean_rr * 100.0)
            rr_cv = min(rr_cv, 50.0)   # saturación anti-explosión en 108

    # -------------------------------------------------------------------------
    # Coherencia entre estimadores CORE (RR y ACF) vs LPM_fused
    #   - Hilbert FUERA de este test
    # -------------------------------------------------------------------------
    core_candidates: List[float] = []
    for v in [lpm_rr, lpm_acf]:
        if _is_valid_lpm(v):
            core_candidates.append(float(v))

    if _is_valid_lpm(lpm_fused) and len(core_candidates) >= 2:
        vals_arr = np.asarray(core_candidates, dtype=np.float32)
        diff_rel = np.abs(vals_arr - lpm_fused) / max(lpm_fused, 1e-6)
        max_diff_core = float(np.max(diff_rel))
        if max_diff_core > 0.35:
            flags.append("LPM_INCONSISTENT")

    # -------------------------------------------------------------------------
    # Hilbert como outlier (SOLO INFORMATIVO)
    # -------------------------------------------------------------------------
    if _is_valid_lpm(lpm_fused) and _is_valid_lpm(lpm_hilb):
        diff_rel_hilb = abs(lpm_hilb - lpm_fused) / max(lpm_fused, 1e-6)
        if diff_rel_hilb > 0.7:
            flags.append("LPM_HILB_OUTLIER")

    # -------------------------------------------------------------------------
    # Gate por SQI desactivado en este modo (debug)
    # -------------------------------------------------------------------------
    # if sqi is not None and sqi < 0.2:
    #     flags.append("LPM_LOW_SQI")

    # -------------------------------------------------------------------------
    # Decisión final de validez (modo debug: sin gate)
    # -------------------------------------------------------------------------
    is_valid = True

    return {
        "lpm": float(lpm_fused),
        "lpm_rr": float(lpm_rr),
        "lpm_acf": float(lpm_acf),
        "lpm_hilbert": float(lpm_hilb),
        "lpm_wavelet": float(lpm_wave),
        "rr_ms_all": rr_ms_all,
        "rr_ms_valid": rr_ms_valid,
        "n_beats": int(n_beats),
        "rr_cv": float(rr_cv),
        "confidence": float(conf_final),
        "rescue_mode": bool(rescue_mode),
        "is_valid": bool(is_valid),
        "flags": flags,
        "peaks_indices": peaks_indices,
        "df_hz": float(_estimate_df_hz(w, fs)),   # te la doy en el siguiente mensaje si no la tienes ya
    }

def _lowpass_filter(signal: np.ndarray, fs: float, fc: float = 8.0, order: int = 4) -> np.ndarray:
    """
    Filtro pasa-bajo Butterworth estable para envolventes y suavizados.
    """
    if fs <= 0 or fc <= 0:
        return signal

    nyq = 0.5 * fs
    if fc >= nyq:
        return signal

    normal_cutoff = fc / nyq
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal)

def smooth_lpm_temporal(lpm_series: Sequence[float],
                        conf_series: Sequence[float],
                        min_conf: float = 0.6,
                        alpha: float = 0.3) -> List[float]:
    """
    Suavizado temporal simple (EMA) de la serie de LPM:
    - Solo suaviza cuando la confianza >= min_conf
    - No modifica puntos de baja confianza (para no maquillar problemas)
    - alpha controla cuánto sigue al valor nuevo (0.3 = bastante suave)
    """
    smoothed: List[float] = []
    prev_smoothed: Optional[float] = None

    for lpm, conf in zip(lpm_series, conf_series):
        # Si el valor no es válido o la confianza es baja, no suavizamos
        if (not _is_valid_lpm(lpm)) or (conf < min_conf):
            smoothed.append(float(lpm))
            # No actualizamos prev_smoothed para no arrastrar valores dudosos
            continue

        if prev_smoothed is None:
            current = float(lpm)
        else:
            current = float(alpha * lpm + (1.0 - alpha) * prev_smoothed)

        smoothed.append(current)
        prev_smoothed = current

    return smoothed

# ==============================================================================
# 3. DF_HZ
# ==============================================================================

# Banda fisiológica de frecuencia dominante (Hz)
PHYSIOLOGICAL_BAND = (0.7, 3.0)   # ~42–180 lpm

# Umbrales de confianza y potencia relativa
STRONG_CONFIDENCE  = 0.35
MEDIUM_CONFIDENCE  = 0.24
STRONG_REL_POWER   = 0.25
MEDIUM_REL_POWER   = 0.15

def get_df_weight(df_tag: str,
                  df_confidence: float,
                  df_rel_power: float,
                  df_strength: str = None) -> float:
    """
    Devuelve un peso 0..1 que indica cuánto debe influir DF_HZ
    en la decisión final de shock / no shock.
    """

    # Peso base por etiqueta
    if df_tag == "physiological_clean":
        base = 0.7
    elif df_tag == "physiological_acceptable":
        base = 0.4
    elif df_tag == "physiological_weak":
        base = 0.2
    elif df_tag == "clean_single_peak":
        # Se tratará aparte en la fusión (modo pro-shock),
        # pero dejamos un peso base alto.
        base = 0.8
    else:
        base = 0.0

    # Ajuste según fuerza global (opcional)
    if df_strength == "strong":
        base *= 1.0
    elif df_strength == "medium":
        base *= 0.8
    elif df_strength == "weak":
        base *= 0.6

    # Ajuste por confianza
    if df_confidence < MEDIUM_CONFIDENCE:
        base *= 0.5
    elif df_confidence < STRONG_CONFIDENCE:
        base *= 0.8

    # Ajuste por potencia relativa
    if df_rel_power < MEDIUM_REL_POWER:
        base *= 0.5
    elif df_rel_power < STRONG_REL_POWER:
        base *= 0.8

    # Clamp final
    base = max(0.0, min(base, 0.9))
    return base


def compute_df_hz_v10(ecg_window: np.ndarray, fs: float,
                      band_low: float = 0.5,
                      band_high: float = 12.0) -> Dict[str, Any]:
    flags: List[str] = []

    # ----------------------------
    # 0. Validaciones básicas
    # ----------------------------
    if not _validate_fs(fs):
        flags.append("DF_INVALID_FS")
        return _empty_df_output(flags)

    w = _ensure_1d(ecg_window)
    min_samples = int(1.5 * fs)
    if w.size < min_samples:
        flags.append("DF_SHORT_WINDOW")
        return _empty_df_output(flags)

    # ----------------------------
    # 1. Filtro + PSD
    # ----------------------------
    w_filt = _bandpass_filter(w, fs, band_low, band_high, order=4)
    if w_filt.size == 0:
        flags.append("DF_FILTER_FAILED")
        return _empty_df_output(flags)

    f, pxx = _compute_psd_welch(w_filt, fs)
    if f.size == 0 or pxx.size == 0:
        flags.append("DF_PSD_FAILED")
        return _empty_df_output(flags)

    band_mask = (f >= band_low) & (f <= band_high)
    if not np.any(band_mask):
        flags.append("DF_NO_BAND_POWER")
        return _empty_df_output(flags)

    f_band = f[band_mask]
    pxx_band = pxx[band_mask]

    # ----------------------------
    # 2. Búsqueda de picos
    # ----------------------------
    try:
        max_pxx = float(np.max(pxx_band))
        height = max_pxx * 0.1 if max_pxx > 0 else 0.0
        distance = max(1, len(pxx_band) // 20)

        peaks, properties = find_peaks(
            pxx_band,
            height=height,
            distance=distance,
            prominence=height * 0.5,
        )
    except Exception:
        peaks = np.array([], dtype=int)
        properties = {"peak_heights": np.array([])}

    n_peaks_found = int(peaks.size)

    # Flag de multi-picos (sobre TODOS los picos, no solo fisiológicos)
    if n_peaks_found > 1:
        flags.append("DF_MULTIPLE_PEAKS")

    # ----------------------------
    # 3. PRIORIZACIÓN FISIOLÓGICA
    #    (0.7–3.0 Hz ≈ 42–180 lpm)
    # ----------------------------
    physio_low = 0.7
    physio_high = 3.0

    dominant_peak_idx: int
    peak_power: float

    if n_peaks_found > 0:
        peak_heights = properties.get("peak_heights", np.array([]))

        # 3.1 Filtrar picos en banda fisiológica
        physiological_peaks = []
        for i, peak_idx in enumerate(peaks):
            peak_freq = float(f_band[peak_idx])
            if physio_low <= peak_freq <= physio_high:
                peak_height = float(peak_heights[i])
                physiological_peaks.append((int(peak_idx), peak_height))

        if physiological_peaks:
            # Tenemos picos fisiológicos -> elegimos el más alto
            physiological_peaks.sort(key=lambda x: x[1], reverse=True)
            dominant_peak_idx = physiological_peaks[0][0]
            peak_power = physiological_peaks[0][1]
            flags.append("DF_PHYSIOLOGICAL_PEAK_SELECTED")
        else:
            # No hay picos fisiológicos -> usar dominante original (no fisiológico)
            idx_highest = int(np.argmax(peak_heights))
            dominant_peak_idx = int(peaks[idx_highest])
            peak_power = float(peak_heights[idx_highest])
            flags.append("DF_NON_PHYSIOLOGICAL_DOMINANT")
    else:
        # No se han detectado picos con find_peaks -> fallback al máximo global
        idx_max = int(np.argmax(pxx_band))
        dominant_peak_idx = idx_max
        peak_power = float(pxx_band[idx_max])

        peak_freq = float(f_band[dominant_peak_idx])
        if not (physio_low <= peak_freq <= physio_high):
            flags.append("DF_NO_PHYSIOLOGICAL_PEAKS")
        else:
            flags.append("DF_PHYSIOLOGICAL_PEAK_SELECTED")

    # ----------------------------
    # 4. DF_HZ y potencias
    # ----------------------------
    df_hz = float(f_band[dominant_peak_idx])
    if not (band_low <= df_hz <= band_high):
        flags.append("DF_OUT_OF_RANGE")
        df_hz = float(np.clip(df_hz, band_low, band_high))

    band_power_total = float(np.trapz(pxx_band, f_band))

    peak_mask = (f_band >= df_hz - 0.5) & (f_band <= df_hz + 0.5)
    if np.any(peak_mask):
        band_power_peak = float(np.trapz(pxx_band[peak_mask], f_band[peak_mask]))
    else:
        band_power_peak = 0.0

    if band_power_total > 0:
        df_rel_power = band_power_peak / band_power_total
    else:
        df_rel_power = 0.0
        flags.append("DF_LOW_POWER")

    # ----------------------------
    # 5. Spectral flatness
    # ----------------------------
    try:
        if _spectral_flatness is not None:
            spectral_flatness_val = float(_spectral_flatness(pxx_band)[0])
        else:
            pxx_pos = pxx_band[pxx_band > 0]
            if pxx_pos.size >= 2:
                geo_mean = float(np.exp(np.mean(np.log(pxx_pos))))
                arith_mean = float(np.mean(pxx_pos))
                spectral_flatness_val = geo_mean / (arith_mean + 1e-12)
            else:
                spectral_flatness_val = 1.0
    except Exception:
        spectral_flatness_val = 1.0

    spectral_flatness_val = float(np.clip(spectral_flatness_val, 0.0, 1.0))

    # ----------------------------
    # 6. Confianza
    # ----------------------------
    confidence = 1.0

    # Potencia relativa del pico
    if df_rel_power < 0.3:
        confidence *= 0.5
    elif df_rel_power < 0.5:
        confidence *= 0.7

    # Flatness (cuanto más plana, peor)
    if spectral_flatness_val > 0.8:
        confidence *= 0.4
    elif spectral_flatness_val > 0.6:
        confidence *= 0.7

    # Ancho del pico
    try:
        widths, _, _, _ = peak_widths(
            pxx_band,
            [dominant_peak_idx],
            rel_height=0.5,
        )
        peak_width_hz = float(widths[0] * (f_band[1] - f_band[0]))
    except Exception:
        peak_width_hz = 0.0

    if peak_width_hz > 2.0:
        confidence *= 0.5
    elif peak_width_hz > 1.0:
        confidence *= 0.8

    # Penalización ligera si hay muchos picos (espectro complejo)
    if n_peaks_found > 2:
        confidence *= 0.7

    confidence = float(np.clip(confidence, 0.0, 1.0))

    # ----------------------------
    # 8. NUEVA CLASIFICACIÓN DF (simple, clara, calibrada)
    # ----------------------------
    is_valid_df, df_tag = classify_df_window(
        df_hz=df_hz,
        conf=confidence,
        rel_power=df_rel_power,
        flatness=spectral_flatness_val,
    )

    is_physio = (physio_low <= df_hz <= physio_high)
    has_physio_peak = ("DF_PHYSIOLOGICAL_PEAK_SELECTED" in flags)

    if is_valid_df:
        # CASO 1: Pico fisiológico priorizado
        if is_physio and has_physio_peak:
            # Relajamos los umbrales para etiquetar clean/acceptable/weak
            if confidence >= 0.30 and df_rel_power >= 0.20:
                df_strength = "strong"
                df_tag = "physiological_clean"
            elif confidence >= 0.20 and df_rel_power >= 0.10:
                df_strength = "medium"
                df_tag = "physiological_acceptable"
            else:
                # Sigue siendo válido, pero lo marcamos como weak
                df_strength = "weak"
                df_tag = "physiological_weak"

        # CASO 2: Frecuencia en rango fisiológico pero sin flag de priorización
        elif is_physio and not has_physio_peak:
            # DF en banda fisiológica pero duda sobre el pico -> weak
            df_strength = "weak"
            df_tag = "physiological_weak"

        # CASO 3: Algún incoherente (flag fisiológico pero df_hz fuera de rango)
        elif (not is_physio) and has_physio_peak:
            df_strength = "none"
            df_tag = "error_physio_not_in_range"

        # CASO 4: No fisiológico -> usar clasificación espectral
        else:
            has_multi = ("DF_MULTIPLE_PEAKS" in flags)

            # Clasificación de fuerza (umbrales algo relajados)
            if confidence >= 0.30 and df_rel_power >= 0.15 and peak_width_hz <= 1.5:
                df_strength = "strong"
            elif confidence >= 0.20 and df_rel_power >= 0.10:
                df_strength = "medium"
            else:
                df_strength = "weak"

            # Clasificación de tipo espectral
            if df_strength == "strong" and not has_multi:
                df_tag = "clean_single_peak"
            elif df_strength in ("strong", "medium") and has_multi:
                df_tag = "structured_multi_peak"
            else:
                df_tag = "noisy_or_uncertain"
    else:
        df_tag = "invalid"
        df_strength = "none"

    # ----------------------------
    # 9. Salida
    # ----------------------------
    return {
        "df_hz": float(df_hz),
        "df_confidence": float(confidence),
        "df_rel_power": float(df_rel_power),
        "spectral_flatness": float(spectral_flatness_val),
        "is_valid_df": bool(is_valid_df),
        "df_tag": df_tag,
        "flags": flags,
    }

# ==============================================================================
# 4. SPEC_POWER 4–10 Hz
# ==============================================================================

def compute_spec_power_4_10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    flags: List[str] = []
    if not _validate_fs(fs):
        flags.append("SPEC_INVALID_FS")
        return _empty_spec_output(flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs):
        flags.append("SPEC_WINDOW_TOO_SHORT")
        return _empty_spec_output(flags)

    w_centered = w - np.median(w)
    try:
        nperseg = min(w_centered.size, int(2.0 * fs))
        nperseg = max(nperseg, 8)
        f, pxx = welch(
            w_centered,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
    except Exception:
        flags.append("SPEC_WELCH_ERROR")
        return _empty_spec_output(flags)

    mask_total = (f >= 0.5) & (f <= 30.0)
    if not np.any(mask_total):
        flags.append("SPEC_NO_TOTAL_BAND")
        return _empty_spec_output(flags)

    f_total = f[mask_total]
    p_total = pxx[mask_total]
    band_power_total = float(np.trapz(p_total, f_total))

    if band_power_total <= 0 or not np.isfinite(band_power_total):
        flags.append("SPEC_ZERO_TOTAL_POWER")
        return _empty_spec_output(flags)

    mask_fv = (f >= 4.0) & (f <= 10.0)
    if np.any(mask_fv):
        f_fv = f[mask_fv]
        p_fv = pxx[mask_fv]
        band_power_fv = float(np.trapz(p_fv, f_fv))
    else:
        band_power_fv = 0.0
        flags.append("SPEC_NO_FV_BAND")

    spec_ratio = (band_power_fv / band_power_total) * 100.0 if band_power_total > 0 else 0.0
    spec_ratio = float(np.clip(spec_ratio, 0.0, 100.0))

    if spec_ratio > 90.0:
        flags.append("SPEC_POWER_VERY_HIGH")
    elif spec_ratio > 50.0:
        flags.append("SPEC_POWER_HIGH")
    elif spec_ratio < 10.0:
        flags.append("SPEC_POWER_VERY_LOW")

    is_valid_spec = band_power_total > 1e-6 and w.size >= int(0.5 * fs)

    return {
        "spec_power_4_10": float(round(spec_ratio, 1)),
        "band_power_total": float(band_power_total),
        "band_power_fv": float(band_power_fv),
        "is_valid_spec": bool(is_valid_spec),
        "flags": flags,
    }


# ==============================================================================
# 5. AMPLITUD
# ==============================================================================

def compute_amp_block_v10(ecg_window: np.ndarray,
                          fs: Optional[float] = None) -> Dict[str, Any]:
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w_clean = w[np.isfinite(w)]

    if w_clean.size == 0:
        flags.append("AMP_ALL_NON_FINITE")
        return _empty_amp_output(flags)

    duration_sec = 0.0
    if fs is not None and fs > 0:
        duration_sec = float(w_clean.size / fs)
        if duration_sec < 0.5:
            flags.append(f"AMP_WINDOW_SHORT_{duration_sec:.2f}s")

    percentiles_list = [5.0, 25.0, 50.0, 75.0, 95.0]
    perc_dict = _compute_robust_percentiles(w_clean, percentiles_list)

    p5 = float(perc_dict.get(5.0, 0.0))
    p25 = float(perc_dict.get(25.0, 0.0))
    p50 = float(perc_dict.get(50.0, 0.0))
    p75 = float(perc_dict.get(75.0, 0.0))
    p95 = float(perc_dict.get(95.0, 0.0))

    try:
        amp_ptp_mv = max(0.0, p95 - p5)
        amp_iqr_mv = max(0.0, p75 - p25)
        amp_median_mv = p50
        amp_rms_mv = _compute_rms_amplitude(w_clean, "median")
    except Exception:
        amp_ptp_mv = amp_iqr_mv = amp_median_mv = amp_rms_mv = 0.0
        flags.append("AMP_METRICS_ERROR")

    if amp_ptp_mv < 1e-6:
        flags.append("AMP_NEARLY_FLAT_SIGNAL")

    is_valid = (
        w_clean.size >= 10 and
        np.isfinite(amp_ptp_mv) and
        np.isfinite(amp_iqr_mv) and
        np.isfinite(amp_rms_mv)
    )

    if not is_valid:
        flags.append("AMP_GLOBAL_INVALID")

    return {
        "amp_ptp_mv": float(amp_ptp_mv),
        "amp_iqr_mv": float(amp_iqr_mv),
        "amp_rms_mv": float(amp_rms_mv),
        "amp_median_mv": float(amp_median_mv),
        "percentiles_raw": {
            "P5": p5,
            "P25": p25,
            "P50": p50,
            "P75": p75,
            "P95": p95,
        },
        "is_valid": bool(is_valid),
        "flags": flags,
        "n_samples": int(w_clean.size),
        "window_duration_sec": float(duration_sec),
    }


# ==============================================================================
# 6. INSTABILITY (VAN)
# ==============================================================================

def compute_instability_van_v10(ecg_window: np.ndarray,
                                fs: float,
                                segment_duration_sec: float = 1.0) -> Dict[str, Any]:
    flags: List[str] = []
    if not _validate_fs(fs):
        flags.append("INST_INVALID_FS")
        return _empty_inst_output(flags, segment_duration_sec)

    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    min_segments = 3
    min_samples = int(fs * segment_duration_sec * min_segments)
    if w.size < min_samples:
        flags.append("INST_NOT_ENOUGH_SAMPLES")
        return _empty_inst_output(flags, segment_duration_sec)

    seg_len = int(fs * segment_duration_sec)
    n_segments = w.size // seg_len
    if n_segments < min_segments:
        flags.append("INST_NOT_ENOUGH_SEGMENTS")
        return _empty_inst_output(flags, segment_duration_sec)

    segment_amps: List[float] = []
    for i in range(n_segments):
        start_idx = i * seg_len
        end_idx = min((i + 1) * seg_len, w.size)
        seg = w[start_idx:end_idx]
        if seg.size < int(0.8 * seg_len):
            continue
        try:
            p5 = np.percentile(seg, 5.0)
            p95 = np.percentile(seg, 95.0)
            amp = max(0.0, p95 - p5)
            segment_amps.append(float(amp))
        except Exception:
            continue

    segment_amps_arr = np.asarray(segment_amps, dtype=float)
    if segment_amps_arr.size < min_segments:
        flags.append("INST_SEGMENT_EXTRACTION_FAILED")
        return _empty_inst_output(flags, segment_duration_sec)

    mean_amp = float(np.mean(segment_amps_arr))
    std_amp = float(np.std(segment_amps_arr))

    if mean_amp < 0.005:
        flags.append("INST_LOW_MEAN_AMPLITUDE")
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": round(mean_amp, 4),
            "std_segment_amp_mv": round(std_amp, 4),
            "segment_count": int(segment_amps_arr.size),
            "segment_duration_sec": float(segment_duration_sec),
            "is_valid": False,
            "flags": flags,
        }

    van_index = std_amp / mean_amp if mean_amp > 0 else 0.0
    if not np.isfinite(van_index):
        van_index = 0.0
        flags.append("INST_VAN_NON_FINITE")

    if van_index > 1.5:
        flags.append("INST_VAN_EXTREME_NUMERIC")
    elif van_index > 0.8:
        flags.append("INST_VAN_HIGH")

    return {
        "van_index": round(float(van_index), 4),
        "mean_segment_amp_mv": round(mean_amp, 4),
        "std_segment_amp_mv": round(std_amp, 4),
        "segment_count": int(segment_amps_arr.size),
        "segment_duration_sec": float(segment_duration_sec),
        "is_valid": True,
        "flags": flags,
    }


# ==============================================================================
# 7. SAMPEN
# ==============================================================================

def compute_sampen_v10(ecg_window: np.ndarray,
                       m: int = 2,
                       r_factor: float = 0.20,
                       min_points: int = 200,
                       max_points: int = 500) -> Dict[str, Any]:
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    N = w.size
    if N < min_points:
        flags.append(f"SAMPEN_TOO_FEW_POINTS_{N}")
        return _empty_sampen_output(flags, m, r_factor)

    if N > max_points:
        step = max(1, N // max_points)
        w = w[::step]
        N = w.size
        flags.append("SAMPEN_DOWNSAMPLED")

    median_val = float(np.median(w))
    w_centered = w - median_val
    sigma = float(np.std(w_centered, ddof=0))

    if sigma < 0.01:
        flags.append("SAMPEN_LOW_VARIANCE")
        return _empty_sampen_output(flags, m, r_factor)

    w_norm = w_centered / sigma
    r = float(r_factor)

    if N - m <= 1:
        flags.append("SAMPEN_TOO_FEW_TEMPLATES")
        return _empty_sampen_output(flags, m, r_factor)

    count_m = 0
    count_m1 = 0
    n_templates = N - m

    for i in range(n_templates - 1):
        templ_i = w_norm[i:i + m + 1]
        for j in range(i + 1, n_templates):
            templ_j = w_norm[j:j + m + 1]
            diff_m = np.max(np.abs(templ_i[:m] - templ_j[:m]))
            if diff_m <= r:
                count_m += 1
                diff_m1 = max(diff_m, abs(templ_i[m] - templ_j[m]))
                if diff_m1 <= r:
                    count_m1 += 1

    total_pairs = n_templates * (n_templates - 1) / 2.0
    if total_pairs <= 0 or count_m == 0:
        flags.append("SAMPEN_INSUFFICIENT_MATCHES")
        return _empty_sampen_output(flags, m, r_factor)

    Bm = count_m / total_pairs
    Bm1 = count_m1 / total_pairs
    epsilon = 1e-10
    ratio = max(Bm1, epsilon) / max(Bm, epsilon)
    sampen_raw = -np.log(ratio)

    if not np.isfinite(sampen_raw):
        flags.append("SAMPEN_NON_FINITE_RESULT")
        sampen_clipped = 0.0
        is_valid = False
    else:
        if sampen_raw < 0.0:
            sampen_raw = 0.0
        if sampen_raw > 3.0:
            flags.append("SAMPEN_CLIPPED_HIGH")
            sampen_raw = 3.0
        sampen_clipped = float(sampen_raw)
        is_valid = True

    return {
        "sampen": round(sampen_clipped, 4),
        "m": m,
        "r": r,
        "n_points": N,
        "sigma_input_mv": round(sigma, 4),
        "norm_method": "median_zscore",
        "matches_m": count_m,
        "matches_m1": count_m1,
        "is_valid": is_valid,
        "flags": flags,
    }


# ==============================================================================
# 8. EDR / RPM
# ==============================================================================

def compute_edr_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    flags: List[str] = []
    if not _validate_fs(fs):
        flags.append("EDR_INVALID_FS")
        return _empty_edr_output(flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs * 4.0):
        flags.append("EDR_WINDOW_TOO_SHORT")
        return _empty_edr_output(flags)

    w_centered = w - np.median(w)
    w_filt = _bandpass_qrs(w_centered, fs)

    abs_f = np.abs(w_filt)
    thr = np.percentile(abs_f, 90.0) * 0.5

    try:
        peaks, props = find_peaks(
            w_filt,
            height=thr,
            distance=int(fs * 0.40),
        )
    except Exception:
        flags.append("EDR_PEAK_DETECTION_ERROR")
        return _empty_edr_output(flags)

    if peaks.size < 4:
        flags.append("EDR_NOT_ENOUGH_BEATS")
        return _empty_edr_output(flags)

    peak_times = peaks.astype(np.float32) / float(fs)
    peak_amps = props["peak_heights"].astype(np.float32)

    fs_resample = 4.0
    t_start = float(peak_times[0])
    t_end = float(peak_times[-1])
    if t_end <= t_start:
        flags.append("EDR_INVALID_TIME_RANGE")
        return _empty_edr_output(flags)

    t_new = np.arange(t_start, t_end, 1.0 / fs_resample, dtype=np.float32)
    if t_new.size < 10:
        flags.append("EDR_INTERPOLATION_TOO_SHORT")
        return _empty_edr_output(flags)

    try:
        from scipy.interpolate import interp1d
        f_interp = interp1d(
            peak_times,
            peak_amps,
            kind="linear",
            fill_value="extrapolate",
            assume_sorted=True,
        )
        edr_signal = f_interp(t_new)
    except Exception:
        flags.append("EDR_INTERPOLATION_ERROR")
        return _empty_edr_output(flags)

    edr_signal = edr_signal - np.mean(edr_signal)

    nperseg = min(edr_signal.size, int(10.0 * fs_resample))
    if nperseg < 8:
        flags.append("EDR_WELCH_TOO_SHORT")
        return _empty_edr_output(flags)

    try:
        f, pxx = welch(
            edr_signal,
            fs=fs_resample,
            nperseg=nperseg,
            detrend="constant",
            scaling="density",
        )
    except Exception:
        flags.append("EDR_WELCH_ERROR")
        return _empty_edr_output(flags)

    mask_resp = (f >= 0.10) & (f <= 0.75)
    if not np.any(mask_resp):
        flags.append("EDR_NO_RESP_BAND")
        return _empty_edr_output(flags)

    f_band = f[mask_resp]
    p_band = pxx[mask_resp]

    total_band_power = float(np.trapz(p_band, f_band))
    if total_band_power <= 0 or not np.isfinite(total_band_power):
        flags.append("EDR_ZERO_BAND_POWER")
        return _empty_edr_output(flags)

    idx_max = int(np.argmax(p_band))
    peak_freq = float(f_band[idx_max])
    peak_power = float(p_band[idx_max])

    spectral_purity = float(peak_power / total_band_power)

    mask_noise = ((f >= 0.01) & (f < 0.10)) | ((f > 0.75) & (f <= 1.0))
    if np.any(mask_noise):
        noise_med = float(np.median(pxx[mask_noise]))
    else:
        noise_med = 0.0
    spectral_snr = float(peak_power / noise_med) if noise_med > 0 else 0.0

    rpm = peak_freq * 60.0
    purity = np.clip(spectral_purity, 0.0, 1.0)
    snr_norm = np.clip(spectral_snr / 10.0, 0.0, 1.0)
    conf_raw = 0.5 * (purity + snr_norm)
    if peaks.size < 8:
        conf_raw *= 0.6

    edr_confidence = float(np.clip(conf_raw, 0.0, 1.0))

    is_valid = (
        edr_confidence > 0.3 and
        6.0 <= rpm <= 45.0 and
        peaks.size >= 4
    )
    if not is_valid:
        flags.append("EDR_INVALID")

    return {
        "rpm": float(round(rpm, 1)),
        "edr_confidence": float(round(edr_confidence, 3)),
        "resp_energy": float(total_band_power),
        "spectral_purity": float(round(spectral_purity, 3)),
        "spectral_snr": float(round(spectral_snr, 2)),
        "n_beats_used": int(peaks.size),
        "is_valid": is_valid,
        "flags": flags,
    }

# ==============================================================================
# 9. API PRINCIPAL + CLASE
# ==============================================================================

def _pick_first(d: Dict[str, Any], keys, default=0.0):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default

def compute_metrics_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    Pipeline completo de métricas para V10 (motor físico).
    NO toma decisiones clínicas, solo calcula bloques.
    """

    # -----------------------------
    # 0) VALIDACIONES BÁSICAS
    # -----------------------------
    if not _validate_fs(fs):
        return {"error": "INVALID_SAMPLING_RATE", "fs": float(fs), "window_samples": 0}

    ecg = _ensure_1d(ecg_window)
    if ecg.size == 0:
        return {"error": "EMPTY_SIGNAL", "fs": float(fs), "window_samples": 0}

    duration_sec = float(ecg.size / fs) if fs > 0 else 0.0

    # -----------------------------
    # 1) BLOQUES DE CÁLCULO V10
    # -----------------------------
    sqi_res = compute_sqi_v10(ecg, fs)

    lpm_res = compute_lpm_v10(ecg, fs, sqi=sqi_res.get("sqi", 1.0))

    # SDNN desde rr_ms_valid de LPM (barato y coherente)
    sdnn_res = compute_sdnn_v10_from_lpm(lpm_res)

    df_res = compute_df_hz_v10(ecg, fs)
    # Normaliza el nombre de confianza (por si cambia en el motor)
    df_res["df_confidence"] = float(_pick_first(df_res, ["df_confidence", "df_conf", "confidence"], 0.0))

    spec_res = compute_spec_power_4_10(ecg, fs)
    amp_res = compute_amp_block_v10(ecg, fs)
    inst_res = compute_instability_van_v10(ecg, fs)
    sampen_res = compute_sampen_v10(ecg)
    edr_res = compute_edr_v10(ecg, fs)
    noise_res = compute_noise_index_v10(ecg, fs)

    # -----------------------------
    # 2) METADATA
    # -----------------------------
    metadata = {
        "version": "1.0.0",
        "fs": float(fs),
        "window_samples": int(ecg.size),
        "duration_sec": duration_sec,
        "sqi_value": float(sqi_res.get("sqi", 0.0)),
        "lpm_value": float(lpm_res.get("lpm", 0.0)),
        "rpm_value": float(edr_res.get("rpm", 0.0)),
        "sdnn_value": float(sdnn_res.get("sdnn_ms", 0.0)),
        "df_hz_value": float(df_res.get("df_hz", 0.0)),
        "df_conf_value": float(df_res.get("df_confidence", 0.0)),
    }

    # -----------------------------
    # 3) RESUMEN DE VALIDEZ
    # -----------------------------
    validity_summary = {
        "sqi_valid": bool(sqi_res.get("is_valid", False)),
        "lpm_valid": bool(lpm_res.get("is_valid", False)),
        "sdnn_valid": bool(sdnn_res.get("is_valid", False)),
        "edr_valid": bool(edr_res.get("is_valid", False)),
        "df_valid": bool(df_res.get("is_valid_df", False)),
        "spec_valid": bool(spec_res.get("is_valid_spec", False)),
        "amp_valid": bool(amp_res.get("is_valid", False)),
        "inst_valid": bool(inst_res.get("is_valid", False)),
        "sampen_valid": bool(sampen_res.get("is_valid", False)),
        "noise_valid": bool(noise_res.get("is_valid", False)),
    }

    valid_count = sum(bool(v) for v in validity_summary.values())
    global_valid = valid_count >= 3

    # -----------------------------
    # 4) SALIDA UNIFICADA
    # -----------------------------
    return {
        "sqi": sqi_res,
        "lpm": lpm_res,
        "sdnn": sdnn_res,
        "df": df_res,
        "spec": spec_res,
        "amp": amp_res,
        "instability": inst_res,
        "sampen": sampen_res,
        "edr": edr_res,
        "noise": noise_res,
        "metadata": metadata,
        "validity_summary": validity_summary,
        "global_valid": bool(global_valid),
        "valid_metrics_count": int(valid_count),
    }


class PintosV10:
    def __init__(self, fs: float = 250.0):
        if not _validate_fs(fs):
            raise ValueError(f"Frecuencia de muestreo inválida: {fs} Hz")
        self.fs = float(fs)
        self._version = "1.0.0"

    def compute_all(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_metrics_v10(ecg_window, self.fs)

    def compute_edr(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_edr_v10(ecg_window, self.fs)

    def compute_lpm(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_lpm_v10(ecg_window, self.fs, sqi=None)

    def compute_sdnn(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        # SDNN depende de RR limpios -> primero LPM
        lpm_res = compute_lpm_v10(ecg_window, self.fs, sqi=None)
        return compute_sdnn_v10_from_lpm(lpm_res)

    def compute_sqi(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_sqi_v10(ecg_window, self.fs)

    @property
    def version(self) -> str:
        return self._version

    @property
    def sampling_rate(self) -> float:
        return self.fs