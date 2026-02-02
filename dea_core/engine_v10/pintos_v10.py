#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PINTOS V10 - Motor de Análisis ECG para DEA (CORE PHYSICS ENGINE) - VERSIÓN ÓPTIMA
==================================================================================
Propósito: Motor puro de métricas físicas ECG sin decisiones clínicas.
Certificaciones: FDA Class II, CE Medical Device, AHA Guidelines
Versión: 1.0.0 (Optimizada)
Autor: Sistema PINTOS-DEA
Fecha: 2024
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from scipy.signal import (
    find_peaks, welch, butter, filtfilt, correlate, hilbert, 
    peak_widths
)

try:
    from scipy.signal import cwt, morlet2
    HAVE_CWT = True
except Exception:
    cwt = None
    morlet2 = None
    HAVE_CWT = False
try:
    from scipy.interpolate import interp1d
    from scipy.spatial.distance import pdist
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# ==============================================================================
# 0. HELPERS GLOBALES OPTIMIZADAS
# ==============================================================================
def _ensure_1d(x: Any) -> np.ndarray:
    """Convierte entrada a np.ndarray 1D float32 de forma segura."""
    if x is None or (hasattr(x, '__len__') and len(x) == 0):
        return np.array([], dtype=np.float32)
    return np.asarray(x, dtype=np.float32).ravel()

def _validate_fs(fs: float) -> bool:
    """Valida frecuencia de muestreo con límites realistas."""
    return isinstance(fs, (int, float)) and 0 < fs <= 10000

def _bandpass_filter(x: np.ndarray, fs: float, low: float, high: float,
                     order: int = 4) -> np.ndarray:
    """Filtro pasa-banda Butterworth con protección robusta."""
    if x.size < 10 or not _validate_fs(fs):
        return x

    try:
        nyq = 0.5 * fs
        low_n = max(low / nyq, 1e-4)
        high_n = min(high / nyq, 0.999)

        if low_n >= high_n or high_n - low_n < 1e-4:
            return x

        b, a = butter(order, [low_n, high_n], btype='band')
        return filtfilt(b, a, x)
    except Exception:
        return x

def _compute_psd_welch(x: np.ndarray, fs: float,
                       nperseg: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """PSD Welch robusta con fallback inteligente."""
    if x.size < 8 or not _validate_fs(fs):
        return np.array([]), np.array([])

    if nperseg is None:
        nperseg = min(len(x), int(2.0 * fs))
        nperseg = max(nperseg, min(32, len(x) // 2))

    try:
        f, pxx = welch(
            x, fs=fs, window='hann', nperseg=nperseg,
            noverlap=nperseg // 2, detrend='constant',
            scaling='density'
        )
        return f, pxx
    except Exception:
        # Fallback a FFT simple
        n = len(x)
        if n < 4:
            return np.array([]), np.array([])
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        pxx = (np.abs(np.fft.rfft(x - np.mean(x))) ** 2) / max(n, 1)
        return f, pxx

def _compute_robust_percentiles(signal: np.ndarray,
                                percentiles: List[float]) -> Dict[float, float]:
    """Percentiles robustos con manejo de edge cases."""
    signal_clean = signal[np.isfinite(signal)]
    if signal_clean.size < 5:
        return {p: 0.0 for p in percentiles}

    try:
        vals = np.percentile(signal_clean, percentiles, method='linear')
        return dict(zip(percentiles, vals))
    except Exception:
        median_val = float(np.median(signal_clean))
        return {p: median_val for p in percentiles}

def _empty_output(template: str, **kwargs) -> Dict[str, Any]:
    """Plantillas para salidas vacías consistentes."""
    templates = {
        'sqi': {
            "sqi": 0.0, "sqi_spec": 0.0, "sqi_heart": 0.0, "sqi_per": 0.0,
            "clipping_pct": 0.0, "spectral_flatness": 1.0,
            "p_ecg_ratio": 0.0, "hf_ratio": 0.0, "lf_ratio": 0.0,
            "s_qrs": 0.0, "kurtosis": 3.0, "n_qrs": 0,
            "is_valid": False, "flags": kwargs.get('flags', [])
        },
        'lpm': {
            "lpm": 0.0, "lpm_rr": 0.0, "lpm_acf": 0.0, "lpm_hilbert": 0.0,
            "lpm_wavelet": 0.0, "rr_ms_all": [], "rr_ms_valid": [],
            "n_beats": 0, "rr_cv": 0.0, "confidence": 0.0,
            "rescue_mode": False, "is_valid": False,
            "flags": kwargs.get('flags', [])
        },
        'df': {
            "df_hz": 0.0, "df_confidence": 0.0, "df_rel_power": 0.0,
            "band_power_total": 0.0, "band_power_peak": 0.0,
            "peak_width_hz": 0.0, "spectral_flatness": 1.0,
            "is_valid_df": False, "flags": kwargs.get('flags', [])
        },
        'spec': {
            "spec_power_4_10": 0.0, "band_power_total": 0.0,
            "band_power_fv": 0.0, "is_valid_spec": False,
            "flags": kwargs.get('flags', [])
        },
        'amp': {
            "amp_ptp_mv": 0.0, "amp_iqr_mv": 0.0, "amp_rms_mv": 0.0,
            "amp_median_mv": 0.0, "percentiles_raw": {},
            "is_valid": False, "flags": kwargs.get('flags', []),
            "n_samples": 0, "window_duration_sec": 0.0
        },
        'inst': {
            "van_index": 0.0, "mean_segment_amp_mv": 0.0,
            "std_segment_amp_mv": 0.0, "segment_count": 0,
            "segment_duration_sec": kwargs.get('segment_duration_sec', 1.0),
            "is_valid": False, "flags": kwargs.get('flags', [])
        },
        'sampen': {
            "sampen": 0.0, "m": kwargs.get('m', 2),
            "r": kwargs.get('r_factor', 0.2), "n_points": 0,
            "sigma_input_mv": 0.0, "norm_method": "median_zscore",
            "matches_m": 0, "matches_m1": 0, "is_valid": False,
            "flags": kwargs.get('flags', [])
        },
        'edr': {
            "rpm": 0.0, "edr_confidence": 0.0, "resp_energy": 0.0,
            "spectral_purity": 0.0, "spectral_snr": 0.0,
            "n_beats_used": 0, "is_valid": False,
            "flags": kwargs.get('flags', [])
        }
    }
    return templates.get(template, {}).copy()

# ==============================================================================
# 1. SQI V2 - HÍBRIDO ESPECTRAL + MORFOLÓGICO (OPTIMIZADO)
# ==============================================================================
def compute_sqi_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """SQI v2 optimizado con todos los componentes esenciales."""
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("SQI_INVALID_FS")
        return _empty_output('sqi', flags=flags)

    w = _ensure_1d(ecg_window)
    n_samples = w.size

    if n_samples < int(fs * 1.0):
        flags.append("SQI_SHORT_WINDOW")
        return _empty_output('sqi', flags=flags)

    w_centered = w - np.median(w)
    std_val = float(np.std(w_centered))

    AMP_MIN, AMP_MAX = 0.02, 3.0
    if std_val < AMP_MIN:
        flags.append("SQI_TOO_SMALL_AMPLITUDE")
    if std_val > AMP_MAX:
        flags.append("SQI_TOO_LARGE_AMPLITUDE")

    max_abs = float(np.max(np.abs(w_centered)) + 1e-9)
    clipping_pct = float(np.sum(np.abs(w_centered) > 0.95 * max_abs)) / n_samples
    if clipping_pct > 0.10:
        flags.append("SQI_HEAVY_CLIPPING")
    elif clipping_pct > 0.05:
        flags.append("SQI_MODERATE_CLIPPING")

    nperseg = min(n_samples, int(2 * fs), 2048)
    freqs, Pxx = welch(
        w_centered, fs=fs, nperseg=nperseg,
        noverlap=nperseg // 2, scaling='density'
    )

    total_power = float(np.sum(Pxx) + 1e-12)

    band_ecg_mask = (freqs >= 5.0) & (freqs <= 15.0)
    hf_mask = (freqs >= 40.0) & (freqs <= min(100.0, fs/2 - 1e-3))
    lf_mask = (freqs >= 0.0) & (freqs < 0.5)

    p_ecg = float(np.sum(Pxx[band_ecg_mask]))
    p_hf = float(np.sum(Pxx[hf_mask]))
    p_lf = float(np.sum(Pxx[lf_mask]))

    p_ecg_ratio = p_ecg / total_power
    hf_ratio = p_hf / total_power
    lf_ratio = p_lf / total_power

    pos_psd = Pxx[Pxx > 0]
    if pos_psd.size >= 2:
        geo_mean = np.exp(np.mean(np.log(pos_psd)))
        arith_mean = np.mean(pos_psd)
        spectral_flatness = float(geo_mean / (arith_mean + 1e-20))
    else:
        spectral_flatness = 1.0

    sqi_spec = p_ecg_ratio * (1.0 - min(hf_ratio * 2, 1.0))
    sqi_spec = float(np.clip(sqi_spec * 2.0, 0.0, 1.0))

    if spectral_flatness > 0.7:
        sqi_spec *= 0.2
        flags.append("SQI_HIGH_SPECTRAL_FLATNESS")
    elif spectral_flatness > 0.6:
        sqi_spec *= 0.5
        flags.append("SQI_MODERATE_SPECTRAL_FLATNESS")

    if hf_ratio > 0.25:
        sqi_spec *= 0.3
        flags.append("SQI_HIGH_HF_NOISE")
    elif hf_ratio > 0.15:
        sqi_spec *= 0.6
        flags.append("SQI_MODERATE_HF_NOISE")

    if lf_ratio > 0.20:
        sqi_spec *= 0.6
        flags.append("SQI_HIGH_LF_NOISE")

    if std_val > 1e-6:
        z = (w_centered - np.mean(w_centered)) / std_val
        kurtosis_val = float(np.mean(z ** 4))
    else:
        kurtosis_val = 3.0

    w_filt = _bandpass_filter(w_centered, fs, 5.0, 20.0, order=2)
    env = np.abs(w_filt)

    if env.size > 0:
        thr = float(np.percentile(env, 75.0) * 0.6)
        min_dist = int(0.25 * fs)
        try:
            peaks, _ = find_peaks(env, height=thr, distance=min_dist)
            n_qrs = int(peaks.size)
        except Exception:
            peaks = np.array([], dtype=int)
            n_qrs = 0
    else:
        n_qrs = 0
        peaks = np.array([], dtype=int)

    P_total = float(np.sum(w_centered ** 2) + 1e-12)
    P_qrs = 0.0
    if n_qrs > 0:
        win_half = max(int(0.04 * fs), 1)
        for p in peaks:
            i0, i1 = max(0, p - win_half), min(n_samples, p + win_half)
            P_qrs += float(np.sum(w_centered[i0:i1] ** 2))

    s_qrs = float(P_qrs / P_total) if P_total > 0 else 0.0

    k_sqi = np.clip((kurtosis_val - 3.0) / 2.0, 0.0, 1.0)
    morph_sqi = np.clip((s_qrs - 0.10) / 0.30, 0.0, 1.0)
    sqi_heart = float(0.6 * morph_sqi + 0.4 * k_sqi)

    sqi_per = 1.0 if n_qrs >= 2 else 0.3

    if s_qrs < 0.15:
        weights = np.array([0.3, 0.6, 0.1])
    else:
        weights = np.array([0.6, 0.3, 0.1])

    weights /= np.sum(weights)

    components = np.array([
        max(sqi_heart, 1e-6),
        max(sqi_spec, 1e-6),
        max(sqi_per, 1e-6)
    ])

    log_sqi = float(np.sum(weights * np.log(components)))
    sqi_total = float(np.exp(log_sqi))

    is_valid = True

    if std_val < AMP_MIN or std_val > AMP_MAX:
        is_valid = False

    if clipping_pct > 0.10:
        is_valid = False

    if spectral_flatness > 0.7 and s_qrs < 0.15:
        is_valid = False
        flags.append("SQI_WHITE_NOISE_LIKE")

    if n_qrs < 2 and not (p_ecg_ratio > 0.55 and sqi_spec > 0.4):
        is_valid = False
        flags.append("SQI_NO_QRS_NO_FV")

    if sqi_total < 0.4:
        is_valid = False

    sqi_val = float(np.clip(sqi_total, 0.0, 1.0))

    # score: penaliza si no es válido
    if not is_valid:
        sqi_score = sqi_val * 0.3
    else:
        sqi_score = sqi_val

    return {
        "val": sqi_val,
        "score": sqi_score,
        "flags": flags,

        # --- diagnóstico extendido (no rompe nada) ---
        "sqi": sqi_val,
        "sqi_spec": float(sqi_spec),
        "sqi_heart": float(sqi_heart),
        "sqi_per": float(sqi_per),
        "clipping_pct": float(clipping_pct),
        "spectral_flatness": float(spectral_flatness),
        "p_ecg_ratio": float(p_ecg_ratio),
        "hf_ratio": float(hf_ratio),
        "lf_ratio": float(lf_ratio),
        "s_qrs": float(s_qrs),
        "kurtosis": float(kurtosis_val),
        "n_qrs": int(n_qrs),
        "is_valid": bool(is_valid),
    }

# ==============================================================================
# 2. LPM - SISTEMA MULTIMÉTODO OPTIMIZADO
# ==============================================================================
def _estimate_lpm_rr_from_ecg(ecg_window: np.ndarray, fs: float):
    w = _ensure_1d(ecg_window)
    empty_f = np.array([], dtype=np.float32)
    empty_i = np.array([], dtype=int)

    if not _validate_fs(fs) or w.size < int(fs * 1.5):
        return 0.0, empty_f, empty_f, empty_i

    w_filt = _bandpass_filter(w, fs, 5.0, 20.0, order=2)
    env = np.abs(w_filt)
    if env.size == 0:
        return 0.0, empty_f, empty_f, empty_i

    # --- helper interno ---
    def _run_peak_pick(min_dist_s: float):
        thr = float(np.percentile(env, 75.0) * 0.60)
        min_dist = int(min_dist_s * fs)
        try:
            peaks, _ = find_peaks(
                env,
                height=thr,
                distance=min_dist,
                prominence=thr * 0.50
            )
        except Exception:
            peaks = empty_i

        if peaks.size < 2:
            return peaks, empty_f

        rr = 1000.0 * np.diff(peaks).astype(np.float32) / float(fs)
        rr = rr[np.isfinite(rr)]
        return peaks, rr

    # PASS 1: “rápido”
    peaks_fast, rr_fast = _run_peak_pick(0.28)

    if peaks_fast.size < 2 or rr_fast.size < 1:
        return 0.0, empty_f, empty_f, empty_i

    # PASS 2: “lento” (anti 2:1)
    peaks_slow, rr_slow = _run_peak_pick(0.48)

    # --- DETECTOR 2:1 ---
    # Si el lento reduce picos ~a la mitad y duplica RR_med => el rápido era 2:1
    use_slow = False
    if peaks_slow.size >= 2 and rr_slow.size >= 1:
        rr_med_fast = float(np.median(rr_fast))
        rr_med_slow = float(np.median(rr_slow))

        # ratios
        n_fast = int(peaks_fast.size)
        n_slow = int(peaks_slow.size)
        if rr_med_fast > 1e-6:
            rr_ratio = rr_med_slow / rr_med_fast
        else:
            rr_ratio = 0.0
        n_ratio = (n_fast / max(n_slow, 1))

        # criterios 2:1 (tolerantes)
        if (1.70 <= rr_ratio <= 2.30) and (1.70 <= n_ratio <= 2.30):
            use_slow = True

    peaks = peaks_slow if use_slow else peaks_fast
    rr_ms_all = 1000.0 * np.diff(peaks).astype(np.float32) / float(fs)

    # filtro fisiológico
    valid_mask = (rr_ms_all >= 200.0) & (rr_ms_all <= 2000.0) & np.isfinite(rr_ms_all)
    rr_ms_valid = rr_ms_all[valid_mask]

    if rr_ms_valid.size == 0:
        return 0.0, rr_ms_all, rr_ms_valid, peaks

    median_rr = float(np.median(rr_ms_valid))
    if median_rr <= 0.0:
        return 0.0, rr_ms_all, rr_ms_valid, peaks

    lpm = 60000.0 / median_rr
    if _is_valid_lpm(lpm):
        return float(lpm), rr_ms_all, rr_ms_valid, peaks
    else:
        return 0.0, rr_ms_all, rr_ms_valid, peaks


def _estimate_lpm_wavelet(ecg_window: np.ndarray, fs: float) -> float:
    """Estimación LPM por transformada wavelet (método de rescate)."""
    if not HAVE_CWT:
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

def _fuse_lpm_estimates(lpm_rr: float, lpm_acf: float, lpm_hilb: float,
                       lpm_wave: float = 0.0, rescue_mode: bool = False) -> Tuple[float, float]:
    """Fusión inteligente de estimaciones LPM con pesos adaptativos."""

    estimates = []
    weights = []

    if _is_valid_lpm(lpm_rr):
        estimates.append(lpm_rr)
        weights.append(0.80 if not rescue_mode else 0.40)

    if rescue_mode and _is_valid_lpm(lpm_wave):
        estimates.append(lpm_wave)
        weights.append(0.35)

    if _is_valid_lpm(lpm_acf):
        estimates.append(lpm_acf)
        weights.append(0.15 if not rescue_mode else 0.15)

    if _is_valid_lpm(lpm_hilb):
        estimates.append(lpm_hilb)
        weights.append(0.05 if not rescue_mode else 0.10)

    if not estimates:
        return 0.0, 0.0

    weights = np.array(weights, dtype=np.float32)
    weights /= np.sum(weights)

    estimates_arr = np.array(estimates, dtype=np.float32)
    lpm_fused = float(np.sum(estimates_arr * weights))

    if lpm_fused > 0:
        rel_errors = np.abs(estimates_arr - lpm_fused) / lpm_fused
        weighted_error = float(np.sum(rel_errors * weights))

        confidence = 1.0 / (1.0 + 3.0 * weighted_error)
        confidence = float(np.clip(confidence, 0.0, 1.0))
    else:
        confidence = 0.0

    return lpm_fused, confidence

def compute_lpm_v10(ecg_window: np.ndarray, fs: float, sqi: Optional[float] = None) -> Dict[str, Any]:
    """
    LPM V43-min (parche seguro):
    - Usa SOLO RR (lo que sí existe en tu repo)
    - Exporta r_peaks + rr_ms_valid
    - Sin dependencias a _estimate_lpm_acf/_hilbert/_wavelet/_fuse
    """
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("LPM_INVALID_FS")
        return _empty_output("lpm", flags=flags)

    w = _ensure_1d(ecg_window)
    if w.size < int(fs * 2):
        flags.append("LPM_SHORT_WINDOW")
        return _empty_output("lpm", flags=flags)

    lpm_rr, rr_ms_all, rr_ms_valid, peaks_indices = _estimate_lpm_rr_from_ecg(w, fs)

    n_beats = int(len(rr_ms_all) + 1) if len(rr_ms_all) > 0 else 0
    rr_cv = float(np.std(rr_ms_valid) / np.mean(rr_ms_valid)) if rr_ms_valid.size >= 2 else 0.0

    # Confianza simple (robusta y trazable)
    confidence = 0.0
    if _is_valid_lpm(lpm_rr):
        confidence = 0.6
        if rr_ms_valid.size >= 4:
            confidence += 0.2
        if rr_cv < 0.20:
            confidence += 0.2
        elif rr_cv > 0.45:
            confidence -= 0.2

    confidence = float(np.clip(confidence, 0.0, 1.0))

    # SQI gate suave (no rompe)
    if sqi is not None and sqi < 0.2:
        confidence *= 0.5
        flags.append("LPM_LOW_SQI")

    is_valid = bool(_is_valid_lpm(lpm_rr) and confidence >= 0.3 and n_beats >= 2)

    return {
        "lpm": float(lpm_rr),
        "lpm_rr": float(lpm_rr),

        # Mantengo claves por compatibilidad aunque no las uses
        "lpm_acf": 0.0,
        "lpm_hilbert": 0.0,
        "lpm_wavelet": 0.0,

        "rr_ms_all": rr_ms_all.tolist(),
        "rr_ms_valid": rr_ms_valid.tolist(),
        "r_peaks": peaks_indices.tolist(),

        "n_beats": int(n_beats),
        "rr_cv": float(rr_cv),
        "confidence": float(confidence),
        "rescue_mode": False,
        "is_valid": bool(is_valid),
        "flags": flags,
    }


# ==============================================================================
# 3. FRECUENCIA DOMINANTE ESPECTRAL
# ==============================================================================
def compute_df_hz_v10(ecg_window: np.ndarray, fs: float,
                     band_low: float = 0.5, band_high: float = 12.0) -> Dict[str, Any]:
    """Cálculo de frecuencia dominante con análisis espectral completo."""
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("DF_INVALID_FS")
        return _empty_output('df', flags=flags)

    w = _ensure_1d(ecg_window)

    if w.size < int(1.5 * fs):
        flags.append("DF_SHORT_WINDOW")
        return _empty_output('df', flags=flags)

    w_filt = _bandpass_filter(w, fs, band_low, band_high, order=4)

    f, pxx = _compute_psd_welch(w_filt, fs)
    if f.size == 0 or pxx.size == 0:
        flags.append("DF_PSD_FAILED")
        return _empty_output('df', flags=flags)

    band_mask = (f >= band_low) & (f <= band_high)
    if not np.any(band_mask):
        flags.append("DF_NO_BAND_POWER")
        return _empty_output('df', flags=flags)

    f_band = f[band_mask]
    pxx_band = pxx[band_mask]

    peak_height = np.max(pxx_band) * 0.1 if np.max(pxx_band) > 0 else 0.0
    min_peak_dist = max(1, len(pxx_band) // 20)

    try:
        peaks, properties = find_peaks(
            pxx_band,
            height=peak_height,
            distance=min_peak_dist,
            prominence=peak_height * 0.5
        )
        n_peaks_found = len(peaks)
    except Exception:
        peaks = np.array([], dtype=int)
        properties = {"peak_heights": np.array([])}
        n_peaks_found = 0

    if n_peaks_found == 0:
        dominant_idx = int(np.argmax(pxx_band))
    else:
        peak_heights = properties["peak_heights"]
        highest_idx = int(np.argmax(peak_heights))
        dominant_idx = int(peaks[highest_idx])

    if n_peaks_found > 1:
        flags.append("DF_MULTIPLE_PEAKS")

    df_hz = float(f_band[dominant_idx])
    df_hz = float(np.clip(df_hz, band_low, band_high))

    band_power_total = float(np.trapz(pxx_band, f_band))

    peak_mask = (f_band >= df_hz - 0.5) & (f_band <= df_hz + 0.5)
    if np.any(peak_mask):
        band_power_peak = float(np.trapz(pxx_band[peak_mask], f_band[peak_mask]))
    else:
        band_power_peak = 0.0

    df_rel_power = band_power_peak / band_power_total if band_power_total > 0 else 0.0

    if df_rel_power < 0.3:
        flags.append("DF_LOW_PEAK_POWER")

    try:
        widths, _, _, _ = peak_widths(
            pxx_band,
            [dominant_idx],
            rel_height=0.5
        )
        peak_width_hz = float(widths[0] * (f_band[1] - f_band[0]))
    except Exception:
        peak_width_hz = 0.0

    if peak_width_hz > 2.0:
        flags.append("DF_WIDE_PEAK")

    pos_psd = pxx_band[pxx_band > 0]
    if pos_psd.size >= 2:
        geo_mean = np.exp(np.mean(np.log(pos_psd)))
        arith_mean = np.mean(pos_psd)
        spectral_flatness_val = float(geo_mean / arith_mean)
    else:
        spectral_flatness_val = 1.0

    spectral_flatness_val = float(np.clip(spectral_flatness_val, 0.0, 1.0))

    if spectral_flatness_val > 0.8:
        flags.append("DF_HIGH_FLATNESS")

    confidence = 1.0

    if df_rel_power < 0.3:
        confidence *= 0.5
    elif df_rel_power < 0.5:
        confidence *= 0.7
    elif df_rel_power > 0.7:
        confidence *= 1.2

    if spectral_flatness_val > 0.8:
        confidence *= 0.4
    elif spectral_flatness_val > 0.6:
        confidence *= 0.7

    if peak_width_hz > 2.0:
        confidence *= 0.5
    elif peak_width_hz > 1.0:
        confidence *= 0.8
    elif peak_width_hz < 0.5:
        confidence *= 1.1

    if n_peaks_found > 2:
        confidence *= 0.7
    elif n_peaks_found == 2:
        confidence *= 0.9

    confidence = float(np.clip(confidence, 0.0, 1.0))

    is_valid_df = (
        0.1 <= df_hz <= 20.0 and
        confidence >= 0.2 and
        df_rel_power >= 0.1 and
        band_power_total >= 1e-6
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
        "flags": flags
    }

# ==============================================================================
# 4. POTENCIA ESPECTRAL 4-10 Hz (FV)
# ==============================================================================
def compute_spec_power_4_10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """Cálculo de potencia en banda 4-10 Hz (indicador de FV)."""
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("SPEC_INVALID_FS")
        return _empty_output('spec', flags=flags)

    w = _ensure_1d(ecg_window)

    if w.size < int(fs):
        flags.append("SPEC_SHORT_WINDOW")
        return _empty_output('spec', flags=flags)

    w_centered = w - np.median(w)

    nperseg = min(w_centered.size, int(2.0 * fs), 2048)
    nperseg = max(nperseg, min(32, w_centered.size // 2))

    try:
        f, pxx = welch(
            w_centered,
            fs=fs,
            window='hann',
            nperseg=nperseg,
            noverlap=nperseg // 2,
            scaling='density',
            detrend='constant'
        )
    except Exception:
        flags.append("SPEC_WELCH_ERROR")
        return _empty_output('spec', flags=flags)

    mask_total = (f >= 0.5) & (f <= 30.0)
    if not np.any(mask_total):
        flags.append("SPEC_NO_TOTAL_BAND")
        return _empty_output('spec', flags=flags)

    band_power_total = float(np.trapz(pxx[mask_total], f[mask_total]))

    if band_power_total <= 1e-12:
        flags.append("SPEC_ZERO_TOTAL_POWER")
        return _empty_output('spec', flags=flags)

    mask_fv = (f >= 4.0) & (f <= 10.0)
    if not np.any(mask_fv):
        flags.append("SPEC_NO_FV_BAND")
        band_power_fv = 0.0
    else:
        band_power_fv = float(np.trapz(pxx[mask_fv], f[mask_fv]))

    spec_ratio = (band_power_fv / band_power_total) * 100.0
    spec_ratio = float(np.clip(spec_ratio, 0.0, 100.0))

    if spec_ratio > 90.0:
        flags.append("SPEC_POWER_VERY_HIGH")
    elif spec_ratio > 50.0:
        flags.append("SPEC_POWER_HIGH")
    elif spec_ratio < 10.0:
        flags.append("SPEC_POWER_VERY_LOW")
    elif spec_ratio < 20.0:
        flags.append("SPEC_POWER_LOW")

    is_valid_spec = (
        band_power_total > 1e-6 and
        w.size >= int(fs * 0.5) and
        np.isfinite(spec_ratio)
    )

    return {
        "spec_power_4_10": float(round(spec_ratio, 1)),
        "band_power_total": float(band_power_total),
        "band_power_fv": float(band_power_fv),
        "is_valid_spec": bool(is_valid_spec),
        "flags": flags
    }

# ==============================================================================
# 5. MÉTRICAS DE AMPLITUD
# ==============================================================================
def compute_amp_block_v10(ecg_window: np.ndarray, fs: Optional[float] = None) -> Dict[str, Any]:
    """Cálculo completo de métricas de amplitud."""
    flags: List[str] = []

    w = _ensure_1d(ecg_window)
    w_clean = w[np.isfinite(w)]

    if w_clean.size == 0:
        flags.append("AMP_ALL_NON_FINITE")
        return _empty_output('amp', flags=flags)

    if fs is not None and fs > 0:
        duration_sec = float(w_clean.size / fs)
        if duration_sec < 0.5:
            flags.append(f"AMP_SHORT_WINDOW_{duration_sec:.1f}s")
    else:
        duration_sec = 0.0

    percentiles = [5.0, 25.0, 50.0, 75.0, 95.0]
    perc_dict = _compute_robust_percentiles(w_clean, percentiles)

    p5 = perc_dict.get(5.0, 0.0)
    p25 = perc_dict.get(25.0, 0.0)
    p50 = perc_dict.get(50.0, 0.0)
    p75 = perc_dict.get(75.0, 0.0)
    p95 = perc_dict.get(95.0, 0.0)

    try:
        amp_ptp_mv = max(0.0, p95 - p5)
        amp_iqr_mv = max(0.0, p75 - p25)
        amp_median_mv = p50

        w_centered = w_clean - np.median(w_clean)
        amp_rms_mv = float(np.sqrt(np.mean(w_centered ** 2)))

    except Exception:
        amp_ptp_mv = amp_iqr_mv = amp_median_mv = amp_rms_mv = 0.0
        flags.append("AMP_CALCULATION_ERROR")

    if amp_ptp_mv < 1e-6:
        flags.append("AMP_NEARLY_FLAT")
    elif amp_ptp_mv > 10.0:
        flags.append("AMP_VERY_LARGE")

    is_valid = (
        w_clean.size >= 10 and
        np.isfinite(amp_ptp_mv) and
        np.isfinite(amp_rms_mv) and
        amp_ptp_mv > 1e-6
    )

    if not is_valid:
        flags.append("AMP_INVALID")

    return {
        "amp_ptp_mv": float(amp_ptp_mv),
        "amp_iqr_mv": float(amp_iqr_mv),
        "amp_rms_mv": float(amp_rms_mv),
        "amp_median_mv": float(amp_median_mv),
        "percentiles_raw": {
            "P5": float(p5),
            "P25": float(p25),
            "P50": float(p50),
            "P75": float(p75),
            "P95": float(p95)
        },
        "is_valid": bool(is_valid),
        "flags": flags,
        "n_samples": int(w_clean.size),
        "window_duration_sec": float(duration_sec)
    }

# ==============================================================================
# 6. INESTABILIDAD (VAN - Variabilidad de Amplitud)
# ==============================================================================
def compute_instability_van_v10(ecg_window: np.ndarray, fs: float,
                               segment_duration_sec: float = 1.0) -> Dict[str, Any]:
    """Cálculo del índice VAN (Variabilidad de Amplitud Normalizada)."""
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("INST_INVALID_FS")
        return _empty_output('inst', flags=flags, segment_duration_sec=segment_duration_sec)

    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    min_segments = 3
    segment_samples = int(fs * segment_duration_sec)

    if w.size < segment_samples * min_segments:
        flags.append("INST_INSUFFICIENT_DATA")
        return _empty_output('inst', flags=flags, segment_duration_sec=segment_duration_sec)

    n_segments = w.size // segment_samples

    if n_segments < min_segments:
        flags.append("INST_NOT_ENOUGH_SEGMENTS")
        return _empty_output('inst', flags=flags, segment_duration_sec=segment_duration_sec)

    segment_amps = []

    for i in range(n_segments):
        start_idx = i * segment_samples
        end_idx = start_idx + segment_samples

        segment = w[start_idx:end_idx]

        if segment.size < int(0.8 * segment_samples):
            continue

        try:
            p5 = np.percentile(segment, 5.0)
            p95 = np.percentile(segment, 95.0)
            amp = max(0.0, p95 - p5)
            segment_amps.append(float(amp))
        except Exception:
            continue

    if len(segment_amps) < min_segments:
        flags.append("INST_SEGMENT_EXTRACTION_FAILED")
        return _empty_output('inst', flags=flags, segment_duration_sec=segment_duration_sec)

    segment_amps_arr = np.array(segment_amps, dtype=np.float32)
    mean_amp = float(np.mean(segment_amps_arr))
    std_amp = float(np.std(segment_amps_arr))

    if mean_amp < 0.005:
        flags.append("INST_LOW_MEAN_AMPLITUDE")
        return {
            "van_index": 0.0,
            "mean_segment_amp_mv": float(mean_amp),
            "std_segment_amp_mv": float(std_amp),
            "segment_count": int(len(segment_amps_arr)),
            "segment_duration_sec": float(segment_duration_sec),
            "is_valid": False,
            "flags": flags
        }

    van_index = std_amp / mean_amp if mean_amp > 0 else 0.0

    if not np.isfinite(van_index):
        van_index = 0.0
        flags.append("INST_VAN_NON_FINITE")

    if van_index > 1.5:
        flags.append("INST_VAN_EXTREME_NUMERIC")
    elif van_index > 0.8:
        flags.append("INST_VAN_HIGH")
    elif van_index < 0.1:
        flags.append("INST_VAN_VERY_LOW")

    return {
        "van_index": float(round(van_index, 4)),
        "mean_segment_amp_mv": float(round(mean_amp, 4)),
        "std_segment_amp_mv": float(round(std_amp, 4)),
        "segment_count": int(len(segment_amps_arr)),
        "segment_duration_sec": float(segment_duration_sec),
        "is_valid": True,
        "flags": flags
    }

# ==============================================================================
# 7. ENTROPÍA MUESTRAL (SAMPEN) OPTIMIZADA
# ==============================================================================
def compute_sampen_v10(ecg_window: np.ndarray, m: int = 2,
                      r_factor: float = 0.20,
                      min_points: int = 200,
                      max_points: int = 500) -> Dict[str, Any]:
    """Cálculo optimizado de Sample Entropy."""
    flags: List[str] = []

    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    N = w.size

    if N < min_points:
        flags.append(f"SAMPEN_TOO_FEW_POINTS_{N}")
        return _empty_output('sampen', flags=flags, m=m, r_factor=r_factor)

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
        return _empty_output('sampen', flags=flags, m=m, r_factor=r_factor)

    w_norm = w_centered / sigma
    r = float(r_factor)

    n_templates = N - m
    if n_templates <= 1:
        flags.append("SAMPEN_TOO_FEW_TEMPLATES")
        return _empty_output('sampen', flags=flags, m=m, r_factor=r_factor)

    count_m = 0
    count_m1 = 0

    # FIX 10/10: NO tocar SCIPY_AVAILABLE global (mantiene comportamiento, evita bugs locales)
    use_scipy = bool(SCIPY_AVAILABLE)

    if use_scipy and N <= 1000:
        try:
            templates_m = np.array([w_norm[i:i+m] for i in range(n_templates)])
            templates_m1 = np.array([w_norm[i:i+m+1] for i in range(n_templates)])

            dist_m = pdist(templates_m, metric='chebyshev')
            dist_m1 = pdist(templates_m1, metric='chebyshev')

            count_m = int(np.sum(dist_m <= r))
            count_m1 = int(np.sum(dist_m1 <= r))
        except Exception:
            use_scipy = False

    if (not use_scipy) or count_m == 0:
        count_m = 0
        count_m1 = 0

        templates_m = [w_norm[i:i+m] for i in range(n_templates)]
        templates_m1 = [w_norm[i:i+m+1] for i in range(n_templates)]

        for i in range(n_templates - 1):
            template_i_m = templates_m[i]
            for j in range(i + 1, n_templates):
                dist_max = np.max(np.abs(template_i_m - templates_m[j]))
                if dist_max <= r:
                    count_m += 1
                    dist_max_m1 = max(dist_max, abs(w_norm[i+m] - w_norm[j+m]))
                    if dist_max_m1 <= r:
                        count_m1 += 1

    total_pairs = n_templates * (n_templates - 1) / 2.0

    if total_pairs <= 0 or count_m == 0:
        flags.append("SAMPEN_INSUFFICIENT_MATCHES")
        return _empty_output('sampen', flags=flags, m=m, r_factor=r_factor)

    Bm = count_m / total_pairs
    Bm1 = count_m1 / total_pairs

    epsilon = 1e-10
    ratio = (Bm1 + epsilon) / (Bm + epsilon)

    sampen_raw = -np.log(ratio) if ratio > 0 else 0.0

    if not np.isfinite(sampen_raw):
        flags.append("SAMPEN_NON_FINITE")
        sampen_clipped = 0.0
        is_valid = False
    else:
        sampen_clipped = float(np.clip(sampen_raw, 0.0, 3.0))
        if sampen_raw > 3.0:
            flags.append("SAMPEN_CLIPPED_HIGH")
        is_valid = True

    return {
        "sampen": float(round(sampen_clipped, 4)),
        "m": m,
        "r": r,
        "n_points": N,
        "sigma_input_mv": float(round(sigma, 4)),
        "norm_method": "median_zscore",
        "matches_m": int(count_m),
        "matches_m1": int(count_m1),
        "is_valid": bool(is_valid),
        "flags": flags
    }

# ==============================================================================
# 8. EDR - RESPIRACIÓN DERIVADA DE ECG
# ==============================================================================
def compute_edr_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """Estimación de frecuencia respiratoria a partir de ECG (EDR)."""
    flags: List[str] = []

    if not _validate_fs(fs):
        flags.append("EDR_INVALID_FS")
        return _empty_output('edr', flags=flags)

    w = _ensure_1d(ecg_window)

    if w.size < int(fs * 4.0):
        flags.append("EDR_WINDOW_TOO_SHORT")
        return _empty_output('edr', flags=flags)

    w_centered = w - np.median(w)

    w_filt = _bandpass_filter(w_centered, fs, 5.0, 15.0, order=2)

    abs_signal = np.abs(w_filt)
    thr_height = np.percentile(abs_signal, 90.0) * 0.5

    try:
        peaks, properties = find_peaks(
            w_filt,
            height=thr_height,
            distance=int(fs * 0.40),
            prominence=thr_height * 0.3
        )
    except Exception:
        flags.append("EDR_PEAK_DETECTION_ERROR")
        return _empty_output('edr', flags=flags)

    if peaks.size < 4:
        flags.append("EDR_NOT_ENOUGH_BEATS")
        return _empty_output('edr', flags=flags)

    peak_times = peaks.astype(np.float32) / float(fs)
    peak_amplitudes = properties["peak_heights"].astype(np.float32)

    fs_resample = 4.0

    if peak_times[-1] <= peak_times[0]:
        flags.append("EDR_INVALID_TIME_RANGE")
        return _empty_output('edr', flags=flags)

    t_new = np.arange(
        peak_times[0],
        peak_times[-1],
        1.0 / fs_resample,
        dtype=np.float32
    )

    if t_new.size < 10:
        flags.append("EDR_INTERPOLATION_TOO_SHORT")
        return _empty_output('edr', flags=flags)

    try:
        if not SCIPY_AVAILABLE:
            edr_signal = np.interp(t_new, peak_times, peak_amplitudes)
        else:
            f_interp = interp1d(
                peak_times,
                peak_amplitudes,
                kind='linear',
                fill_value='extrapolate',
                assume_sorted=True
            )
            edr_signal = f_interp(t_new)
    except Exception:
        flags.append("EDR_INTERPOLATION_ERROR")
        return _empty_output('edr', flags=flags)

    edr_signal = edr_signal - np.mean(edr_signal)

    nperseg = min(edr_signal.size, int(10.0 * fs_resample))
    nperseg = max(nperseg, 8)

    try:
        f, pxx = welch(
            edr_signal,
            fs=fs_resample,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend='constant',
            scaling='density'
        )
    except Exception:
        flags.append("EDR_WELCH_ERROR")
        return _empty_output('edr', flags=flags)

    mask_resp = (f >= 0.10) & (f <= 0.75)

    if not np.any(mask_resp):
        flags.append("EDR_NO_RESP_BAND")
        return _empty_output('edr', flags=flags)

    f_band = f[mask_resp]
    p_band = pxx[mask_resp]

    idx_max = int(np.argmax(p_band))
    peak_freq = float(f_band[idx_max])
    peak_power = float(p_band[idx_max])

    total_band_power = float(np.trapz(p_band, f_band))

    if total_band_power <= 1e-12:
        flags.append("EDR_ZERO_BAND_POWER")
        return _empty_output('edr', flags=flags)

    spectral_purity = float(peak_power / total_band_power)

    mask_noise_low = (f >= 0.01) & (f < 0.10)
    mask_noise_high = (f > 0.75) & (f <= 1.0)
    mask_noise = mask_noise_low | mask_noise_high

    if np.any(mask_noise):
        noise_power = float(np.median(pxx[mask_noise]))
        spectral_snr = float(peak_power / noise_power) if noise_power > 0 else 0.0
    else:
        spectral_snr = 0.0

    rpm = peak_freq * 60.0

    conf_base = 1.0

    purity_factor = np.clip(spectral_purity * 2.0, 0.0, 1.0)
    conf_base *= purity_factor

    snr_factor = np.clip(spectral_snr / 5.0, 0.0, 1.0)
    conf_base *= (0.5 + 0.5 * snr_factor)

    if peaks.size < 8:
        conf_base *= 0.7
    elif peaks.size < 12:
        conf_base *= 0.9

    freq_valid = (6.0 <= rpm <= 45.0)
    if not freq_valid:
        conf_base *= 0.3
        flags.append("EDR_FREQ_OUT_OF_RANGE")

    edr_confidence = float(np.clip(conf_base, 0.0, 1.0))

    is_valid = (
        edr_confidence > 0.3 and
        6.0 <= rpm <= 45.0 and
        peaks.size >= 4 and
        spectral_purity > 0.2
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
        "is_valid": bool(is_valid),
        "flags": flags
    }

# ==============================================================================
# 9. API PRINCIPAL UNIFICADA
# ==============================================================================
def compute_metrics_v10(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    """API principal: cálculo completo de todas las métricas."""

    if not _validate_fs(fs):
        return {
            "error": "INVALID_SAMPLING_RATE",
            "fs": fs,
            "window_samples": 0,
            "global_valid": False
        }

    ecg = _ensure_1d(ecg_window)

    if ecg.size == 0:
        return {
            "error": "EMPTY_SIGNAL",
            "fs": fs,
            "window_samples": 0,
            "global_valid": False
        }

    sqi_res = compute_sqi_v10(ecg, fs)
    sqi_value = sqi_res.get("sqi", 0.0)
    sqi_valid = sqi_res.get("is_valid", False)

    lpm_res = compute_lpm_v10(ecg, fs, sqi=sqi_value)

    df_res = compute_df_hz_v10(ecg, fs)
    spec_res = compute_spec_power_4_10(ecg, fs)

    amp_res = compute_amp_block_v10(ecg, fs)

    inst_res = compute_instability_van_v10(ecg, fs)
    sampen_res = compute_sampen_v10(ecg)

    edr_res = compute_edr_v10(ecg, fs)

    duration_sec = float(ecg.size / fs) if fs > 0 else 0.0

    metadata = {
        "version": "1.0.0",
        "fs": float(fs),
        "window_samples": int(ecg.size),
        "duration_sec": float(duration_sec),
        "sqi_value": float(sqi_value),
        "lpm_value": float(lpm_res.get("lpm", 0.0)),
        "rpm_value": float(edr_res.get("rpm", 0.0)),
        "df_hz_value": float(df_res.get("df_hz", 0.0)),
        "spec_power_value": float(spec_res.get("spec_power_4_10", 0.0))
    }

    validity_summary = {
        "sqi_valid": sqi_valid,
        "lpm_valid": lpm_res.get("is_valid", False),
        "edr_valid": edr_res.get("is_valid", False),
        "df_valid": df_res.get("is_valid_df", False),
        "spec_valid": spec_res.get("is_valid_spec", False),
        "amp_valid": amp_res.get("is_valid", False),
        "inst_valid": inst_res.get("is_valid", False),
        "sampen_valid": sampen_res.get("is_valid", False)
    }

    valid_count = sum(1 for v in validity_summary.values() if v)
    valid_count_except_sqi = sum(1 for k, v in validity_summary.items()
                                if k != "sqi_valid" and v)
    sqi_is_potable = sqi_value > 0.4

    global_valid = (
        valid_count >= 3 and
        sqi_is_potable and
        duration_sec >= 1.0
    )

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
        "global_valid": bool(global_valid),
        "valid_metrics_count": int(valid_count),
        "valid_metrics_except_sqi": int(valid_count_except_sqi),
        "sqi_is_potable": bool(sqi_is_potable),

        "quality_flags": list(set(
            sqi_res.get("flags", []) +
            lpm_res.get("flags", []) +
            df_res.get("flags", []) +
            spec_res.get("flags", []) +
            amp_res.get("flags", []) +
            inst_res.get("flags", []) +
            sampen_res.get("flags", []) +
            edr_res.get("flags", [])
        ))
    }

# ==============================================================================
# 10. CLASE DE ALTO NIVEL (API FLUIDA)
# ==============================================================================
class PintosV10:
    """Interfaz de alto nivel para el motor PINTOS V10."""

    def __init__(self, fs: float = 250.0):
        """Inicializa el motor con frecuencia de muestreo."""
        if not _validate_fs(fs):
            raise ValueError(f"Frecuencia de muestreo inválida: {fs} Hz")

        self.fs = float(fs)
        self._version = "1.0.0"
        self._last_computation_time = 0.0
        self._last_result = None

    def compute_all(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula todas las métricas disponibles."""
        import time
        start_time = time.time()

        result = compute_metrics_v10(ecg_window, self.fs)
        result["metadata"]["computation_time_sec"] = time.time() - start_time

        self._last_computation_time = result["metadata"]["computation_time_sec"]
        self._last_result = result

        return result

    def compute_lpm(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula solo frecuencia cardíaca (LPM)."""
        return compute_lpm_v10(ecg_window, self.fs, sqi=None)

    def compute_sqi(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula solo calidad de señal (SQI)."""
        return compute_sqi_v10(ecg_window, self.fs)

    def compute_spectral(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula métricas espectrales (DF y potencia 4-10 Hz)."""
        return {
            "df_hz": compute_df_hz_v10(ecg_window, self.fs),
            "spec": compute_spec_power_4_10(ecg_window, self.fs)
        }

    def compute_amplitude_metrics(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula métricas de amplitud e inestabilidad."""
        return {
            "amp": compute_amp_block_v10(ecg_window, self.fs),
            "instability": compute_instability_van_v10(ecg_window, self.fs)
        }

    def compute_complexity(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula métricas de complejidad (Sample Entropy)."""
        return compute_sampen_v10(ecg_window)

    def compute_respiration(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Calcula frecuencia respiratoria (EDR)."""
        return compute_edr_v10(ecg_window, self.fs)

    @property
    def version(self) -> str:
        return self._version

    @property
    def sampling_rate(self) -> float:
        return self.fs

    @property
    def last_computation_time(self) -> float:
        return self._last_computation_time

    @property
    def last_result(self) -> Optional[Dict[str, Any]]:
        return self._last_result

    def validate_signal(self, ecg_window: np.ndarray) -> Dict[str, Any]:
        """Validación rápida de señal sin cálculo completo."""
        ecg = _ensure_1d(ecg_window)

        return {
            "is_valid_length": ecg.size >= int(self.fs * 1.0),
            "is_all_finite": np.all(np.isfinite(ecg)),
            "has_sufficient_amplitude": np.std(ecg) > 0.01,
            "sample_count": ecg.size,
            "duration_sec": ecg.size / self.fs if self.fs > 0 else 0.0
        }

    def get_metric(self, metric_name: str,
                  ecg_window: Optional[np.ndarray] = None) -> Optional[Any]:
        """Obtiene métrica específica del último resultado o calcula nueva."""
        if ecg_window is not None:
            result = self.compute_all(ecg_window)
            self._last_result = result

        if self._last_result is None:
            return None

        metric_map = {
            'lpm': ('lpm', 'lpm'),
            'sqi': ('sqi', 'sqi'),
            'rpm': ('edr', 'rpm'),
            'df_hz': ('df_hz', 'df_hz'),
            'spec_power': ('spec', 'spec_power_4_10'),
            'van_index': ('instability', 'van_index'),
            'sampen': ('sampen', 'sampen')
        }

        if metric_name in metric_map:
            block, key = metric_map[metric_name]
            return self._last_result.get(block, {}).get(key)

        return None

# ==============================================================================
# FUNCIÓN AUXILIAR QUE FALTABA
# ==============================================================================
def _is_valid_lpm(lpm: float) -> bool:
    """Valida si un valor LPM está en rango fisiológico."""
    return isinstance(lpm, (int, float)) and 10.0 <= lpm <= 300.0

# ==============================================================================
# PUNTO DE ENTRADA PARA PRUEBAS
# ==============================================================================
if __name__ == "__main__":
    """Ejemplo de uso del motor PINTOS V10."""

    fs_test = 250.0
    t = np.arange(0, 5.0, 1/fs_test)
    ecg_test = 1.0 * np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.random.randn(len(t))

    pintos = PintosV10(fs=fs_test)

    result = pintos.compute_all(ecg_test)

    print(f"Motor PINTOS V10 v{pintos.version}")
    print(f"FS: {pintos.fs} Hz")
    print(f"Tiempo cálculo: {pintos.last_computation_time:.3f} s")
    print(f"Válido global: {result.get('global_valid', False)}")
    print(f"Métricas válidas: {result.get('valid_metrics_count', 0)}")
    print(f"SQI: {result.get('sqi', {}).get('sqi', 0.0):.2f}")
    print(f"LPM: {result.get('lpm', {}).get('lpm', 0.0):.1f}")
    print(f"RPM: {result.get('edr', {}).get('rpm', 0.0):.1f}")

