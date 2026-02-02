#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE DF_HZ V10.1 (Dominant Frequency + Peak Width)
====================================================
Filosofía: SOLO EMPUJA SHOCK (score 0..+3). Nunca veta.

Añade:
- peak_width_hz (FWHM aproximado sobre PSD)
- Penalización de confianza si el pico es "aguja" (artefacto periódico)
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# SciPy opcional (preferido)
try:
    from scipy.signal import welch
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _ensure_1d(x: np.ndarray) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    return np.asarray(x, dtype=float).reshape(-1)


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _safe_bandpower(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    if freqs.size == 0 or psd.size == 0:
        return 0.0
    m = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(m):
        return 0.0
    return float(np.trapz(psd[m], freqs[m]))


def _compute_psd(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    x = _ensure_1d(x)
    x = x[np.isfinite(x)]
    if x.size < int(max(256, fs * 1.0)) or fs <= 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    x = x - float(np.median(x))

    if _HAS_SCIPY:
        nperseg = int(min(max(512, fs * 2), x.size))
        if nperseg < 256:
            nperseg = int(min(max(256, fs * 1), x.size))
        if nperseg < 128:
            return np.array([], dtype=float), np.array([], dtype=float)

        freqs, psd = welch(
            x,
            fs=fs,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
        )
        return np.asarray(freqs, float), np.asarray(psd, float)

    # Fallback FFT (sin SciPy)
    n = int(2 ** np.floor(np.log2(x.size)))
    n = max(256, n)
    xw = x[:n]
    win = np.hanning(n)
    X = np.fft.rfft(xw * win)
    psd = (np.abs(X) ** 2) / (np.sum(win ** 2) * fs + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return np.asarray(freqs, float), np.asarray(psd, float)


def _peak_width_fwhm(freqs: np.ndarray, psd: np.ndarray, idx_peak: int, f_lo: float, f_hi: float) -> float:
    """
    Ancho de pico por FWHM (Full Width at Half Maximum) dentro del rango [f_lo, f_hi].
    """
    if freqs.size == 0 or psd.size == 0:
        return 0.0
    if idx_peak < 0 or idx_peak >= psd.size:
        return 0.0

    peak_val = float(psd[idx_peak])
    if not np.isfinite(peak_val) or peak_val <= 0:
        return 0.0

    half = 0.5 * peak_val

    # limitar a banda
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band):
        return 0.0

    i0 = int(np.where(band)[0][0])
    i1 = int(np.where(band)[0][-1])

    left = idx_peak
    while left > i0 and psd[left] >= half:
        left -= 1

    right = idx_peak
    while right < i1 and psd[right] >= half:
        right += 1

    f_left = float(freqs[left])
    f_right = float(freqs[right])
    width = max(0.0, f_right - f_left)
    return float(width)


def bloque_df_hz_v10_1(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    if fs is None or fs <= 0 or w.size < int(max(256, fs * 1.0)):
        return {
            "df_hz": 0.0,
            "peak_width_hz": 0.0,
            "purity": 0.0,
            "fv_ratio": 0.0,
            "band_power": 0.0,
            "score_df_hz": 0,
            "confidence": 0.0,
            "flags": ["DF_TOO_SHORT_OR_INVALID_FS"],
            "metrics": {},
            "is_valid": False,
            "source": "welch" if _HAS_SCIPY else "fft_fallback",
        }

    freqs, psd = _compute_psd(w, float(fs))
    if freqs.size == 0 or psd.size == 0:
        return {
            "df_hz": 0.0,
            "peak_width_hz": 0.0,
            "purity": 0.0,
            "fv_ratio": 0.0,
            "band_power": 0.0,
            "score_df_hz": 0,
            "confidence": 0.0,
            "flags": ["DF_PSD_FAILED"],
            "metrics": {},
            "is_valid": False,
            "source": "welch" if _HAS_SCIPY else "fft_fallback",
        }

    nyq = 0.5 * float(fs)

    # Banda principal de análisis
    f_lo = 0.5
    f_hi = min(15.0, nyq - 1e-6)
    m_band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(m_band):
        return {
            "df_hz": 0.0,
            "peak_width_hz": 0.0,
            "purity": 0.0,
            "fv_ratio": 0.0,
            "band_power": 0.0,
            "score_df_hz": 0,
            "confidence": 0.0,
            "flags": ["DF_NO_BAND_SUPPORT"],
            "metrics": {},
            "is_valid": False,
            "source": "welch" if _HAS_SCIPY else "fft_fallback",
        }

    freqs_b = freqs[m_band]
    psd_b = psd[m_band]

    idx_local = int(np.argmax(psd_b))
    df_hz = float(freqs_b[idx_local])
    peak_power = float(psd_b[idx_local])
    band_power = float(np.trapz(psd_b, freqs_b))

    # purity: pico relativo vs energía total en banda
    purity = float(_clamp(peak_power / (band_power + 1e-12), 0.0, 1.0))

    # fv_ratio: potencia 3.5–8 Hz / potencia 0.5–15 Hz
    fv_lo, fv_hi = 3.5, min(8.0, nyq - 1e-6)
    p_fv = _safe_bandpower(freqs, psd, fv_lo, fv_hi)
    p_total = _safe_bandpower(freqs, psd, f_lo, f_hi)
    fv_ratio = float(_clamp(p_fv / (p_total + 1e-12), 0.0, 1.0))

    # peak width (FWHM) dentro de banda
    idx_peak_global = int(np.where(m_band)[0][0] + idx_local)
    peak_width_hz = _peak_width_fwhm(freqs, psd, idx_peak_global, f_lo, f_hi)

    # Flags descriptivos
    if 3.5 <= df_hz <= 8.0:
        flags.append("DF_FV_BAND")
    elif 3.0 <= df_hz <= 9.5:
        flags.append("DF_BORDERLINE_FV_BAND")
    else:
        flags.append("DF_OUTSIDE_FV_BAND")

    if purity < 0.12:
        flags.append("DF_LOW_PURITY")
    elif purity < 0.18:
        flags.append("DF_MODERATE_PURITY")
    else:
        flags.append("DF_GOOD_PURITY")

    # Ancho de pico (artefacto periódico típico: muy estrecho)
    if peak_width_hz > 0 and peak_width_hz < 0.60:
        flags.append("DF_NEEDLE_PEAK_VERY_NARROW")
    elif peak_width_hz > 0 and peak_width_hz < 1.00:
        flags.append("DF_NEEDLE_PEAK_NARROW")
    elif peak_width_hz > 2.50:
        flags.append("DF_BROAD_PEAK")

    # Score (solo empuja)
    score = 0
    if 3.5 <= df_hz <= 8.0 and purity >= 0.22:
        score = 3
    elif 3.5 <= df_hz <= 8.0 and purity >= 0.16:
        score = 2
    elif 3.0 <= df_hz <= 9.5 and purity >= 0.14:
        score = 1
    else:
        score = 0

    # Confianza base (como tus analistas)
    # --- FIX V21: CONFIANZA SEMÁNTICA ---
    conf = 20.0 
    
    # La pureza solo suma si la frecuencia es peligrosa (>3.2 Hz)
    if df_hz < 2.8:
        purity_factor = 0.0 
    elif df_hz > 3.2:
        purity_factor = 1.0
    else:
        purity_factor = (df_hz - 2.8) / 0.4 # Rampa 2.8-3.2

    conf += 60.0 * _clamp(purity / 0.30, 0.0, 1.0) * purity_factor
    conf += 20.0 * _clamp(fv_ratio / 0.55, 0.0, 1.0)

    # Ajuste por ancho de pico
    if peak_width_hz > 0 and peak_width_hz < 0.60:
        conf *= 0.55
        flags.append("DF_CONF_PENALTY_NEEDLE")
        if score > 0:
            score = max(0, score - 1)
            flags.append("DF_SCORE_DOWNGRADED_NEEDLE")
    elif peak_width_hz > 0 and peak_width_hz < 1.00:
        conf *= 0.75
        flags.append("DF_CONF_PENALTY_NARROW")
    elif peak_width_hz > 2.50:
        conf *= 1.05
        flags.append("DF_CONF_BONUS_BROAD")

    conf = float(_clamp(conf, 0.0, 100.0))

    return {
        "df_hz": float(df_hz),
        "peak_width_hz": float(peak_width_hz),
        "purity": float(purity),
        "fv_ratio": float(fv_ratio),
        "band_power": float(band_power),
        "score_df_hz": int(score),           # 0..+3
        "confidence": float(conf),           # 0..100
        "flags": flags,
        "metrics": {
            "fs": float(fs),
            "n_samples": int(w.size),
            "duration_sec": float(w.size / float(fs)),
            "nyquist_hz": float(nyq),
            "peak_power": float(peak_power),
            "p_fv": float(p_fv),
            "p_total": float(p_total),
            "purity_def": "peak_power / band_power (0.5-15Hz)",
            "peak_width_def": "FWHM approx in PSD",
        },
        "is_valid": True,
        "source": "welch" if _HAS_SCIPY else "fft_fallback",
    }