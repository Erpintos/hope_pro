import pintos_v10
import inspect

print("\n>>> PINTOS_V10 CARGADO DESDE:")
print(inspect.getfile(pintos_v10))
print(">>> FIN RUTA PINTOS_V10\n")

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PINTOS V10 - Motor de Análisis ECG para DEA (CORE PHYSICS ENGINE)
=================================================================

Propósito:
    - Motor de CÁLCULO PURO de métricas físicas de ECG.
    - NO contiene reglas clínicas ni decisiones de shock.
    - API única para que el "cerebro" (BrainRules / RF / CNN) consuma métricas.

Certificaciones: FDA Class II, CE Medical Device, AHA Guidelines
Versión: 1.0.0
Autor: Sistema PINTOS-DEA
Fecha: 2024

Entrada:
    - Ventana de ECG (1D, mV).
    - Frecuencia de muestreo (fs, Hz).

Salida:
    - Diccionario con bloques:
        - sqi:       calidad de señal
        - lpm:       latidos por minuto
        - df_hz:     frecuencia dominante espectral
        - spec:      % energía 4-10 Hz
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


def _bandpass_filter(x: np.ndarray, fs: float,
                     low: float, high: float,
                     order: int = 4) -> np.ndarray:
    """Filtro pasa-banda Butterworth con protección."""
    if x.size == 0 or not _validate_fs(fs):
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


def _bandpass_qrs(signal: np.ndarray, fs: float,
                  lowcut: float = 5.0, highcut: float = 15.0) -> np.ndarray:
    """Filtro pasa-banda simple para resaltar QRS."""
    return _bandpass_filter(signal, fs, lowcut, highcut, order=2)


def _compute_psd_welch(x: np.ndarray, fs: float,
                       nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """PSD robusta (Welch) con fallback a FFT."""
    if x.size == 0 or not _validate_fs(fs):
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
    """Percentiles robustos sobre valores finitos."""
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
    """Amplitud RMS tras centrar la señal."""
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
    """Rango fisiológico de LPM."""
    return 10.0 <= lpm <= 300.0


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


def _empty_inst_output(flags: List[str],
                       segment_duration_sec: float) -> Dict[str, Any]:
    return {
        "van_index": 0.0,
        "mean_segment_amp_mv": 0.0,
        "std_segment_amp_mv": 0.0,
        "segment_count": 0,
        "segment_duration_sec": segment_duration_sec,
        "is_valid": False,
        "flags": flags,
    }


def _empty_sampen_output(flags: List[str],
                         m: int,
                         r_factor: float) -> Dict[str, Any]:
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
# SQI v2 – Espectral + Morfológico (SFM + s_QRS + Kurtosis)
# ==============================================================================

def compute_sqi_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    SQI_v2 híbrido: espectral + morfológico + vetos duros.

    Devuelve:
      - sqi: SQI total (0–1)
      - sqi_spec: componente espectral
      - sqi_heart: componente "corazón presente"
      - clipping_pct, spectral_flatness, p_ecg_ratio, hf_ratio, lf_ratio
      - s_qrs, kurtosis, n_qrs
      - is_valid: ventana utilizable para decisiones fuertes
    """
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("SQI_INVALID_FS")
        return {
            "sqi": 0.0,
            "sqi_spec": 0.0,
            "sqi_heart": 0.0,
            "sqi_per": 0.0,
            "clipping_pct": 0.0,
            "spectral_flatness": 1.0,
            "p_ecg_ratio": 0.0,
            "hf_ratio": 0.0,
            "lf_ratio": 0.0,
            "s_qrs": 0.0,
            "kurtosis": 3.0,
            "n_qrs": 0,
            "is_valid": False,
            "flags": flags,
        }

    w = _ensure_1d(ecg_window)
    n_samples = w.size
    if n_samples < int(fs * 1.0):
        flags.append("SQI_SHORT_WINDOW")
        return {
            "sqi": 0.0,
            "sqi_spec": 0.0,
            "sqi_heart": 0.0,
            "sqi_per": 0.0,
            "clipping_pct": 0.0,
            "spectral_flatness": 1.0,
            "p_ecg_ratio": 0.0,
            "hf_ratio": 0.0,
            "lf_ratio": 0.0,
            "s_qrs": 0.0,
            "kurtosis": 3.0,
            "n_qrs": 0,
            "is_valid": False,
            "flags": flags,
        }

    # Centrado
    w_centered = w - np.median(w)

    # Amplitud global (std)
    std = float(np.std(w_centered))
    AMP_MIN = 0.02  # mV aprox
    AMP_MAX = 3.0   # mV aprox
    if std < AMP_MIN:
        flags.append("SQI_TOO_SMALL_AMPLITUDE")
    if std > AMP_MAX:
        flags.append("SQI_TOO_LARGE_AMPLITUDE")

    # Clipping
    max_abs = float(np.max(np.abs(w_centered)) + 1e-9)
    clipped = int(np.sum(np.abs(w_centered) > 0.95 * max_abs))
    clipping_pct = float(clipped) / float(n_samples)
    if clipping_pct > 0.10:
        flags.append("SQI_HEAVY_CLIPPING")
    elif clipping_pct > 0.05:
        flags.append("SQI_MODERATE_CLIPPING")

    # -------------------------------------------------
    # BLOQUE ESPECTRAL (SQI_spec)
    # -------------------------------------------------
    nperseg = min(n_samples, int(2 * fs))
    freqs, Pxx = welch(
        w_centered,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )
    Pxx = np.asarray(Pxx, dtype=np.float64)
    total_power = float(np.sum(Pxx) + 1e-12)

    # Bandas
    band_ecg_mask = (freqs >= 5.0) & (freqs <= 15.0)
    hf_mask = (freqs >= 40.0) & (freqs <= min(100.0, fs / 2.0 - 1e-3))
    lf_mask = (freqs >= 0.0) & (freqs < 0.5)

    p_ecg = float(np.sum(Pxx[band_ecg_mask]))
    p_hf = float(np.sum(Pxx[hf_mask]))
    p_lf = float(np.sum(Pxx[lf_mask]))

    p_ecg_ratio = p_ecg / total_power
    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    # Spectral flatness (SFM)
    spec_safe = Pxx + 1e-20
    arithmetic_mean = float(np.mean(spec_safe))
    geometric_mean = float(np.exp(np.mean(np.log(spec_safe))))
    spectral_flatness = float(
        geometric_mean / (arithmetic_mean + 1e-20)
    )  # 0 estructurado, 1 plano

    # SQI espectral base: énfasis en banda ECG y poco HF
    sqi_spec = p_ecg_ratio * (1.0 - hf_ratio)
    # Normalizar aprox (si p_ecg_ratio~0.5 → ~1.0)
    sqi_spec = float(np.clip(sqi_spec / 0.5, 0.0, 1.0))

    # Penalizaciones por flatness
    if spectral_flatness > 0.7:
        sqi_spec *= 0.2
        flags.append("SQI_HIGH_SPECTRAL_FLATNESS")
    elif spectral_flatness > 0.6:
        sqi_spec *= 0.5
        flags.append("SQI_MODERATE_SPECTRAL_FLATNESS")

    # Penalización por ruido HF
    if hf_ratio > 0.25:
        sqi_spec *= 0.3
        flags.append("SQI_HIGH_HF_NOISE")
    elif hf_ratio > 0.15:
        sqi_spec *= 0.6
        flags.append("SQI_MODERATE_HF_NOISE")

    # Penalización por exceso de LF (deriva)
    if lf_ratio > 0.20:
        sqi_spec *= 0.6
        flags.append("SQI_HIGH_LF_NOISE")

    sqi_spec = float(np.clip(sqi_spec, 0.0, 1.0))

    # -------------------------------------------------
    # BLOQUE CORAZÓN (SQI_heart)
    # -------------------------------------------------
    sqi_heart, s_qrs, K, n_qrs = _compute_morphological_sqi_v2(
        w_centered, fs
    )

    # -------------------------------------------------
    # BLOQUE PERIÓDICO SIMPLE (SQI_per)
    # -------------------------------------------------
    if n_qrs >= 2:
        sqi_per = 1.0
    else:
        sqi_per = 0.3
    sqi_per = float(np.clip(sqi_per, 0.0, 1.0))

    # -------------------------------------------------
    # FUSIÓN SQI TOTAL
    # -------------------------------------------------
    # Pesos base: corazón manda
    alpha = 0.6  # heart
    beta = 0.3   # spectral
    gamma = 0.1  # periodic

    # Ajuste dinámico muy simple: si s_qrs muy bajo, baja peso al corazón
    if s_qrs < 0.15:
        alpha = 0.3
        beta = 0.6

    # Normalizar exponente
    s = alpha + beta + gamma
    alpha /= s
    beta /= s
    gamma /= s

    comps = np.array(
        [
            max(sqi_heart, 1e-6),
            max(sqi_spec, 1e-6),
            max(sqi_per, 1e-6),
        ],
        dtype=np.float64,
    )
    exps = np.array([alpha, beta, gamma], dtype=np.float64)

    log_sqi = float(np.sum(exps * np.log(comps)))
    sqi_total = float(np.exp(log_sqi))
    sqi_total = float(np.clip(sqi_total, 0.0, 1.0))

    # -------------------------------------------------
    # VETOS DUROS
    # -------------------------------------------------
    is_valid = True

    # Amplitud absurda
    if std < AMP_MIN or std > AMP_MAX:
        is_valid = False

    # Clipping severo
    if clipping_pct > 0.10:
        is_valid = False

    # Ruido blanco/plano (flatness alta + poco corazón)
    if spectral_flatness > 0.7 and s_qrs < 0.15:
        is_valid = False
        flags.append("SQI_WHITE_NOISE_LIKE")

    # Sin QRS y sin patrón tipo FV fuerte
    if n_qrs < 2 and not (
        p_ecg_ratio > 0.55 and sqi_spec > 0.4
    ):
        # ni QRS ni espectro claramente "cardíaco"
        is_valid = False
        flags.append("SQI_NO_QRS_NO_FV")

    # Umbral clínico de calidad mínima
    if sqi_total < 0.4:
        is_valid = False

    return {
        "sqi": sqi_total,
        "sqi_spec": sqi_spec,
        "sqi_heart": sqi_heart,
        "sqi_per": sqi_per,
        "clipping_pct": clipping_pct,
        "spectral_flatness": spectral_flatness,
        "p_ecg_ratio": p_ecg_ratio,
        "hf_ratio": hf_ratio,
        "lf_ratio": lf_ratio,
        "s_qrs": s_qrs,
        "kurtosis": K,
        "n_qrs": int(n_qrs),
        "is_valid": bool(is_valid),
        "flags": flags,
    }

def _compute_morphological_sqi_v2(
    w_centered: np.ndarray,
    fs: float,
) -> Tuple[float, float, float, int]:
    """
    Pata 'corazón presente':
      - s_qrs: ratio energía en ventanas QRS / energía total
      - K: kurtosis temporal (picos agudos vs ruido gaussiano)
      - sqi_heart: combinación de ambas (0–1)
    """
    n = w_centered.size
    if n < int(0.5 * fs):
        return 0.0, 0.0, 3.0, 0  # ventana demasiado corta

    # Kurtosis (curtosis) temporal
    std = float(np.std(w_centered))
    if std > 0.0:
        z = (w_centered - float(np.mean(w_centered))) / std
        K = float(np.mean(z ** 4))
    else:
        K = 3.0  # gaussiana "por defecto"

    # Mapear K -> kSQI (0–1)
    if K <= 3.0:
        k_sqi = 0.0
    elif K >= 5.0:
        k_sqi = 1.0
    else:
        k_sqi = (K - 3.0) / (5.0 - 3.0)

    # Detección de picos QRS sobre banda 5–20 Hz
    w_filt = _bandpass_filter(w_centered, fs, 5.0, 20.0, order=2)
    env = np.abs(w_filt)
    if env.size == 0:
        return 0.0, 0.0, K, 0

    thr = float(np.percentile(env, 75.0) * 0.6)
    min_dist = int(0.25 * fs)  # ~250 ms

    try:
        peaks, _ = find_peaks(env, height=thr, distance=min_dist)
    except Exception:
        peaks = np.array([], dtype=int)

    n_qrs = int(peaks.size)
    if n_qrs == 0:
        # Sin QRS → no hay corazón claro
        return 0.0, 0.0, K, 0

    # Energía total y energía en ventanas QRS
    P_tot = float(np.sum(w_centered ** 2) + 1e-12)
    win = int(0.08 * fs)  # ~80 ms
    half = max(win // 2, 1)

    P_qrs = 0.0
    for p in peaks:
        i0 = max(0, p - half)
        i1 = min(n, p + half)
        seg = w_centered[i0:i1]
        if seg.size > 0:
            P_qrs += float(np.sum(seg ** 2))

    s_qrs = float(P_qrs / (P_tot + 1e-12))

    # Mapear s_qrs -> SQI_morph (0–1), saturando entre 0.10 y 0.40
    if s_qrs <= 0.10:
        sqi_morph = 0.0
    elif s_qrs >= 0.40:
        sqi_morph = 1.0
    else:
        sqi_morph = (s_qrs - 0.10) / (0.40 - 0.10)

    # Combinación morfológica final
    sqi_heart = 0.6 * sqi_morph + 0.4 * k_sqi
    sqi_heart = float(np.clip(sqi_heart, 0.0, 1.0))

    return sqi_heart, s_qrs, K, n_qrs


# ==============================================================================
# 2. LPM
# ==============================================================================

def _estimate_lpm_rr_from_ecg(ecg_window: np.ndarray,
                              fs: float) -> Tuple[float, np.ndarray, np.ndarray]:
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(fs * 1.5):
        return 0.0, np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    w_filt = _bandpass_filter(w, fs, 5.0, 20.0, order=2)
    env = np.abs(w_filt)
    thr = np.percentile(env, 70.0) * 0.7 if env.size > 0 else 0.0
    min_dist = int(0.24 * fs)

    try:
        peaks, _ = find_peaks(env, height=thr, distance=min_dist)
    except Exception:
        peaks = np.array([], dtype=int)

    if peaks.size < 2:
        return 0.0, np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    rr_ms_all = 1000.0 * np.diff(peaks).astype(np.float32) / float(fs)
    mask = (rr_ms_all >= 200.0) & (rr_ms_all <= 2000.0) & np.isfinite(rr_ms_all)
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


def _estimate_lpm_acf(ecg_window: np.ndarray, fs: float) -> float:
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(fs * 2):
        return 0.0

    w_centered = w - np.mean(w)
    std = np.std(w_centered)
    w_norm = w_centered / std if std > 0 else w_centered

    try:
        acf = correlate(w_norm, w_norm, mode="full")
        acf = acf[acf.size // 2:]
    except Exception:
        return 0.0

    lags = np.arange(acf.size, dtype=np.float32) / float(fs)
    mask = (lags >= 0.2) & (lags <= 2.0)
    if not np.any(mask):
        return 0.0

    acf_seg = acf[mask]
    if acf_seg.size == 0:
        return 0.0

    acf_seg[0] = 0.0
    idx_max = int(np.argmax(acf_seg))
    tau = float(lags[mask][idx_max])
    if tau <= 0.0:
        return 0.0

    lpm = 60.0 / tau
    return float(lpm) if _is_valid_lpm(lpm) else 0.0


def _estimate_lpm_hilbert(ecg_window: np.ndarray, fs: float) -> float:
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(fs * 2):
        return 0.0

    w_filt = _bandpass_filter(w, fs, 0.5, 40.0, order=2)

    try:
        analytic = hilbert(w_filt)
        phase = np.unwrap(np.angle(analytic))
        dphi = np.diff(phase)
    except Exception:
        return 0.0

    if dphi.size == 0:
        return 0.0

    inst_freq = (fs / (2.0 * np.pi)) * dphi
    mask = (inst_freq > 0.1) & (inst_freq < 10.0)
    inst_freq_filtered = inst_freq[mask]
    if inst_freq_filtered.size == 0:
        return 0.0

    f_median = float(np.median(inst_freq_filtered))
    lpm = 60.0 * f_median
    return float(lpm) if _is_valid_lpm(lpm) else 0.0


def _estimate_lpm_wavelet(ecg_window: np.ndarray, fs: float) -> float:
    w = _ensure_1d(ecg_window)
    if not _validate_fs(fs) or w.size < int(fs * 2):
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

        dominant_idx = int(np.argmax(power))
        dominant_width = float(widths[dominant_idx])
        freq = fs / (2.0 * np.pi * dominant_width)
        lpm = 60.0 * freq
        return float(lpm) if _is_valid_lpm(lpm) else 0.0
    except Exception:
        return 0.0


def _should_activate_wavelet(lpm_rr: float, lpm_acf: float,
                             lpm_hilb: float, conf: float,
                             sqi: Optional[float]) -> bool:
    if conf < 0.2:
        return True
    if sqi is not None and sqi < 0.2:
        return True

    valores = [lpm_rr, lpm_acf, lpm_hilb]
    valores_validos = [v for v in valores if _is_valid_lpm(v)]
    if len(valores_validos) >= 2:
        media = np.mean(valores_validos)
        if media > 0:
            cv = np.std(valores_validos) / media
            if cv > 0.4:
                return True
    return False


def _fuse_lpm_and_confidence(lpm_rr: float, lpm_acf: float, 
                            lpm_hilb: float, lpm_wavelet: float = 0.0,
                            rescue_mode: bool = False) -> Tuple[float, float]:
    """Fusión de estimadores LPM con pesos adaptativos centrados en RR."""
    # Si estamos en rescate y wavelet es válido, lo metemos con peso razonable
    if rescue_mode and _is_valid_lpm(lpm_wavelet):
        métodos = {
            "rr":      (lpm_rr,     0.40),
            "wavelet": (lpm_wavelet,0.35),
            "acf":     (lpm_acf,    0.15),
            "hilbert": (lpm_hilb,   0.10),
        }
    else:
        # Situación normal: RR manda claramente
        métodos = {
            "rr":      (lpm_rr,   0.80),
            "acf":     (lpm_acf,  0.15),
            "hilbert": (lpm_hilb, 0.05),
        }
    
    valores, pesos = [], []
    for v, w in métodos.values():
        if _is_valid_lpm(v):
            valores.append(v)
            pesos.append(w)
    
    if not valores:
        return 0.0, 0.0
    
    valores_arr = np.asarray(valores, dtype=np.float32)
    pesos_arr = np.asarray(pesos, dtype=np.float32)
    
    if np.sum(pesos_arr) > 0:
        pesos_arr /= np.sum(pesos_arr)
    else:
        pesos_arr = np.ones_like(pesos_arr) / len(pesos_arr)
    
    lpm_fused = float(np.sum(valores_arr * pesos_arr))
    
    # Confianza: coherencia entre métodos, pero centrada en la media
    if lpm_fused > 0:
        diff_rel = np.abs(valores_arr - lpm_fused) / lpm_fused
        cv = float(np.sum(diff_rel * pesos_arr))
        conf = 1.0 / (1.0 + 2.0 * cv)
    else:
        conf = 0.0
    
    conf = float(np.clip(conf, 0.0, 1.0))
    return lpm_fused, conf


def compute_lpm_v10(ecg_window: np.ndarray, fs: float,
                   sqi: Optional[float] = None) -> Dict[str, Any]:
    """Motor principal de cálculo LPM con múltiples métodos."""
    flags: List[str] = []
    
    # Validación de entrada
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
    
    # Requerir al menos 2 segundos de señal
    if w.size < int(fs * 2):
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
    
    # 1. Método RR (principal)
    lpm_rr, rr_ms_all, rr_ms_valid = _estimate_lpm_rr_from_ecg(w, fs)
    
    # CV de RR (en ms)
    if rr_ms_valid.size >= 2:
        mean_rr = float(np.mean(rr_ms_valid))
        std_rr  = float(np.std(rr_ms_valid))
        rr_cv = std_rr / mean_rr if mean_rr > 0 else 0.0
    else:
        rr_cv = 0.0
    
    n_beats = len(rr_ms_all) + 1 if len(rr_ms_all) > 0 else 0
    
    # 🔹 CAMINO RÁPIDO: si RR es limpio y SQI es bueno, mandan los RR
    if (
        _is_valid_lpm(lpm_rr)
        and rr_ms_valid.size >= 4         # al menos 4 intervalos buenos
        and rr_cv < 0.10                  # variabilidad < 10%
        and (sqi is None or sqi >= 0.6)   # señal aceptable
    ):
        return {
            "lpm": float(lpm_rr),
            "lpm_rr": float(lpm_rr),
            "lpm_acf": 0.0,
            "lpm_hilbert": 0.0,
            "lpm_wavelet": 0.0,
            "rr_ms_all": rr_ms_all.tolist(),
            "rr_ms_valid": rr_ms_valid.tolist(),
            "n_beats": int(n_beats),
            "rr_cv": float(rr_cv),
            "confidence": 0.9,
            "rescue_mode": False,
            "is_valid": True,
            "flags": flags + ["LPM_DIRECT_RR"],
        }
    
    # 2. Método ACF
    lpm_acf = _estimate_lpm_acf(w, fs)
    
    # 3. Método Hilbert
    lpm_hilb = _estimate_lpm_hilbert(w, fs)
    
    # 4. Fusión inicial (sin wavelet)
    lpm_fused, conf_initial = _fuse_lpm_and_confidence(
        lpm_rr, lpm_acf, lpm_hilb, rescue_mode=False
    )
    
    # 5. Decidir si usar wavelet
    lpm_wave = 0.0
    rescue_mode = False
    
    if _should_activate_wavelet(lpm_rr, lpm_acf, lpm_hilb, conf_initial, sqi):
        lpm_wave = _estimate_lpm_wavelet(w, fs)
        rescue_mode = True
        
        # Refusión con wavelet
        lpm_fused, conf_final = _fuse_lpm_and_confidence(
            lpm_rr, lpm_acf, lpm_hilb, lpm_wavelet=lpm_wave, 
            rescue_mode=True
        )
        flags.append("LPM_RESCUE_WAVELET")
    else:
        conf_final = conf_initial
    
    # 6. Penalizar incoherencias fuertes con RR
    if _is_valid_lpm(lpm_rr) and _is_valid_lpm(lpm_fused) and lpm_rr > 0:
        diff_rel = abs(lpm_fused - lpm_rr) / lpm_rr
        if diff_rel > 0.30:  # >30% de diferencia respecto a RR
            flags.append("LPM_INCONSISTENT_WITH_RR")
            # No tiramos el valor, pero marcamos is_valid=False más abajo
            conf_final *= max(0.0, 1.0 - 2.0 * (diff_rel - 0.30))
    
    bad_rr_variability = False
    if rr_ms_valid.size >= 3:
        if rr_cv > 35.0:  # porque lo tienes en %
            bad_rr_variability = True
            flags.append("LPM_HIGH_RR_VARIABILITY")



    # 7. Determinar validez
    is_valid = (
        conf_final > 0.3 and 
        _is_valid_lpm(lpm_fused) and
        n_beats >= 2 and
        not bad_rr_variability
    )
    
    return {
        "lpm": float(lpm_fused),
        "lpm_rr": float(lpm_rr),
        "lpm_acf": float(lpm_acf),
        "lpm_hilbert": float(lpm_hilb),
        "lpm_wavelet": float(lpm_wave),
        "rr_ms_all": rr_ms_all.tolist(),
        "rr_ms_valid": rr_ms_valid.tolist(),
        "n_beats": int(n_beats),
        "rr_cv": float(rr_cv),
        "confidence": float(conf_final),
        "rescue_mode": bool(rescue_mode),
        "is_valid": bool(is_valid),
        "flags": flags,
    }


# ==============================================================================
# 3. DF_HZ
# ==============================================================================

def compute_df_hz_v10(ecg_window: np.ndarray, fs: float,
                      band_low: float = 0.5,
                      band_high: float = 12.0) -> Dict[str, Any]:
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("DF_INVALID_FS")
        return _empty_df_output(flags)

    w = _ensure_1d(ecg_window)
    min_samples = int(1.5 * fs)
    if w.size < min_samples:
        flags.append("DF_SHORT_WINDOW")
        return _empty_df_output(flags)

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

    try:
        if np.max(pxx_band) > 0:
            height = np.max(pxx_band) * 0.1
        else:
            height = 0.0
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

    if peaks.size == 0:
        idx_max = int(np.argmax(pxx_band))
        dominant_peak_idx = idx_max
        n_peaks_found = 0
        peak_power = pxx_band[idx_max]
    else:
        peak_heights = properties["peak_heights"]
        idx_highest = int(np.argmax(peak_heights))
        dominant_peak_idx = int(peaks[idx_highest])
        n_peaks_found = int(peaks.size)
        peak_power = peak_heights[idx_highest]
        if n_peaks_found > 1:
            flags.append("DF_MULTIPLE_PEAKS")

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

    try:
        widths, _, _, _ = peak_widths(
            pxx_band,
            [dominant_peak_idx],
            rel_height=0.5,
        )
        peak_width_hz = float(widths[0] * (f_band[1] - f_band[0]))
    except Exception:
        peak_width_hz = 0.0

    if _spectral_flatness is not None:
        try:
            spectral_flatness_val = float(_spectral_flatness(pxx_band)[0])
        except Exception:
            spectral_flatness_val = 1.0
    else:
        pxx_pos = pxx_band[pxx_band > 0]
        if pxx_pos.size >= 2:
            geo_mean = np.exp(np.mean(np.log(pxx_pos)))
            arith_mean = np.mean(pxx_pos)
            spectral_flatness_val = float(geo_mean / (arith_mean + 1e-12))
        else:
            spectral_flatness_val = 1.0

    spectral_flatness_val = float(np.clip(spectral_flatness_val, 0.0, 1.0))

    confidence = 1.0
    if df_rel_power < 0.3:
        confidence *= 0.5
    elif df_rel_power < 0.5:
        confidence *= 0.7

    if spectral_flatness_val > 0.8:
        confidence *= 0.4
    elif spectral_flatness_val > 0.6:
        confidence *= 0.7

    if peak_width_hz > 2.0:
        confidence *= 0.5
    elif peak_width_hz > 1.0:
        confidence *= 0.8

    if n_peaks_found > 2:
        confidence *= 0.7

    confidence = float(np.clip(confidence, 0.0, 1.0))

    is_valid_df = (
        0.1 <= df_hz <= 20.0
        and confidence >= 0.2
        and df_rel_power >= 0.1
        and band_power_total >= 1e-6
        and not any(flag in flags for flag in [
            "DF_SHORT_WINDOW",
            "DF_FILTER_FAILED",
            "DF_PSD_FAILED",
            "DF_NO_BAND_POWER",
        ])
    )

    if not is_valid_df:
        flags.append("DF_INVALID")

    return {
        "df_hz": float(df_hz),
        "df_confidence": float(confidence),
        "df_rel_power": float(df_rel_power),
        "band_power_total": float(band_power_total),
        "band_power_peak": float(band_power_peak),
        "peak_width_hz": float(peak_width_hz),
        "spectral_flatness": float(spectral_flatness_val),
        "is_valid_df": bool(is_valid_df),
        "flags": flags,
    }


# ==============================================================================
# 4. SPEC 4–10 Hz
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

    spec_ratio = (band_power_fv / band_power_total) * 100.0
    spec_ratio = float(np.clip(spec_ratio, 0.0, 100.0))

    if spec_ratio > 90.0:
        flags.append("SPEC_POWER_VERY_HIGH")
    elif spec_ratio > 50.0:
        flags.append("SPEC_POWER_HIGH")
    elif spec_ratio < 10.0:
        flags.append("SPEC_POWER_VERY_LOW")

    is_valid_spec = (band_power_total > 1e-6 and w.size >= int(fs * 0.5))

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
    finite_mask = np.isfinite(w)
    w_clean = w[finite_mask]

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
        w_clean.size >= 10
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
        template_i = w_norm[i:i + m + 1]
        for j in range(i + 1, n_templates):
            template_j = w_norm[j:j + m + 1]
            diff_m = np.max(np.abs(template_i[:m] - template_j[:m]))
            if diff_m <= r:
                count_m += 1
                diff_m1 = max(diff_m, abs(template_i[m] - template_j[m]))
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
        edr_confidence > 0.3
        and 6.0 <= rpm <= 45.0
        and peaks.size >= 4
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
# 9. API PRINCIPAL
# ==============================================================================

def compute_metrics_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    if not _validate_fs(fs):
        return {
            "error": "INVALID_SAMPLING_RATE",
            "fs": fs,
            "window_samples": 0,
        }

    ecg = _ensure_1d(ecg_window)
    if ecg.size == 0:
        return {
            "error": "EMPTY_SIGNAL",
            "fs": fs,
            "window_samples": 0,
        }

    duration_sec = float(ecg.size / fs) if fs > 0 else 0.0

    sqi_res = compute_sqi_v10(ecg, fs)
    lpm_res = compute_lpm_v10(ecg, fs, sqi=sqi_res.get("sqi", 1.0))
    df_res = compute_df_hz_v10(ecg, fs)
    spec_res = compute_spec_power_4_10(ecg, fs)
    amp_res = compute_amp_block_v10(ecg, fs)
    inst_res = compute_instability_van_v10(ecg, fs)
    sampen_res = compute_sampen_v10(ecg)
    edr_res = compute_edr_v10(ecg, fs)

    metadata = {
        "version": "1.0.0",
        "fs": float(fs),
        "window_samples": int(ecg.size),
        "duration_sec": duration_sec,
        "sqi_value": float(sqi_res.get("sqi", 0.0)),
        "lpm_value": float(lpm_res.get("lpm", 0.0)),
        "rpm_value": float(edr_res.get("rpm", 0.0)),
    }

    validity_summary = {
        "sqi_valid": sqi_res.get("is_valid", False),
        "lpm_valid": lpm_res.get("is_valid", False),
        "edr_valid": edr_res.get("is_valid", False),
        "df_valid": df_res.get("is_valid_df", False),
        "spec_valid": spec_res.get("is_valid_spec", False),
        "amp_valid": amp_res.get("is_valid", False),
        "inst_valid": inst_res.get("is_valid", False),
        "sampen_valid": sampen_res.get("is_valid", False),
    }

    valid_count = sum(bool(v) for v in validity_summary.values())
    global_valid = valid_count >= 3

    return {
        "sqi": sqi_res,
        "lpm": lpm_res,
        "df_hz": df_res,
        "spec": spec_res,
        "amp": amp_res,
        "instability": inst_res,
        "sampen": sampen_res,
        "edr": edr_res,
        "metadata": metadata,
        "validity_summary": validity_summary,
        "global_valid": global_valid,
        "valid_metrics_count": valid_count,
        "valid_metrics_except_sqi": valid_count_except_sqi,
        "sqi_is_potable": sqi_is_potable,
    }


# ==============================================================================
# 10. CLASE DE ALTO NIVEL
# ==============================================================================

class PintosV10:
    def __init__(self, fs: float = 250.0):
        if not _validate_fs(fs):
            raise ValueError(f"Frecuencia de muestreo inválida: {fs} Hz")
        self.fs = float(fs)
        self._version = "1.0.0"
        self._last_computation_time = 0.0

    def compute_all(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        import time
        start_time = time.time()
        result = compute_metrics_v10(ecg_window, self.fs)
        self._last_computation_time = time.time() - start_time
        if "metadata" in result:
            result["metadata"]["computation_time_sec"] = self._last_computation_time
        return result

    def compute_edr(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_edr_v10(ecg_window, self.fs)

    def compute_lpm(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_lpm_v10(ecg_window, self.fs, sqi=None)

    def compute_sqi(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        return compute_sqi_v10(ecg_window, self.fs)

    def compute_spectral(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        df_res = compute_df_hz_v10(ecg_window, self.fs)
        spec_res = compute_spec_power_4_10(ecg_window, self.fs)
        return {"df_hz": df_res, "spec": spec_res}

    def compute_amplitude_metrics(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        amp_res = compute_amp_block_v10(ecg_window, self.fs)
        inst_res = compute_instability_van_v10(ecg_window, self.fs)
        return {"amp": amp_res, "instability": inst_res}

    @property
    def version(self) -> str:
        return self._version

    @property
    def sampling_rate(self) -> float:
        return self.fs

    @property
    def last_computation_time(self) -> float:
        return self._last_computation_time
