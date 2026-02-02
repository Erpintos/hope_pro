#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE SQI V10.1 (con detección 50/60 Hz)
=========================================
Filosofía: SOLO VETO (score -3..0). Nunca empuja shock.

Añade:
- line_ratio_50hz (49–51) / (5–40)
- line_ratio_60hz (59–61) / (5–40)
- Penalización directa del SQI si line_ratio supera umbral
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple
import numpy as np

try:
    from scipy.signal import welch
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def _ensure_1d(x: np.ndarray) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    return np.asarray(x, dtype=float).reshape(-1)


def evaluate_sqi_v10(ecg_window, fs):
    return bloque_sqi_v10_1(ecg_window, fs)


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _safe_ratio(num: float, den: float, eps: float = 1e-12) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or den <= 0:
        return 0.0
    return float(num / (den + eps))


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

    # Fallback FFT
    n = int(2 ** np.floor(np.log2(x.size)))
    n = max(256, n)
    xw = x[:n]
    win = np.hanning(n)
    X = np.fft.rfft(xw * win)
    psd = (np.abs(X) ** 2) / (np.sum(win ** 2) * fs + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return np.asarray(freqs, float), np.asarray(psd, float)


def _bandpower(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    if freqs.size == 0 or psd.size == 0:
        return 0.0
    m = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(m):
        return 0.0
    return float(np.trapz(psd[m], freqs[m]))


def bloque_sqi_v10_1(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    flags: List[str] = []

    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    if fs is None or fs <= 0 or w.size < int(max(256, fs * 1.0)):
        return {
            "sqi": 0.0,
            "score_sqi": 0,
            "confidence": 0.0,
            "is_valid": False,
            "flags": ["SQI_TOO_SHORT_OR_INVALID_FS"],
            "metrics": {},
            "source": "welch" if _HAS_SCIPY else "fft_fallback",
        }

    # Amplitud robusta
    p95 = float(np.percentile(w, 95))
    p5 = float(np.percentile(w, 5))
    amp_ptp = float(max(0.0, p95 - p5))
    amp_rms = float(np.sqrt(np.mean((w - float(np.median(w))) ** 2)))

    # Flatline heurística
    med = float(np.median(w))
    flat_thr = max(1e-6, 0.01 * (np.std(w) + 1e-12))
    flat_frac = float(np.mean(np.abs(w - med) <= flat_thr))

    # Clipping heurística (sin conocer full-scale real)
    absw = np.abs(w - med)
    max_abs = float(np.max(absw) + 1e-12)
    clip_thr = 0.98 * max_abs
    clip_frac = float(np.mean(absw >= clip_thr))

    # Derivada (ruido HF)
    d = np.diff(w)
    dstd = float(np.std(d)) if d.size > 0 else 0.0

    freqs, psd = _compute_psd(w, float(fs))
    nyq = 0.5 * float(fs)

    # Bandas
    p_5_15 = _bandpower(freqs, psd, 5.0, min(15.0, nyq - 1e-6))            # ECG útil
    p_0_5_40 = _bandpower(freqs, psd, 0.5, min(40.0, nyq - 1e-6))          # total útil para ratios
    p_hf = _bandpower(freqs, psd, 40.0, min(100.0, nyq - 1e-6))            # ruido HF

    ecg_ratio = float(_clamp(_safe_ratio(p_5_15, p_0_5_40), 0.0, 1.0))
    hf_ratio = float(_clamp(_safe_ratio(p_hf, p_0_5_40), 0.0, 1.0))

    # Line noise 50/60 Hz (si cabe en Nyquist)
    p_5_40 = _bandpower(freqs, psd, 5.0, min(40.0, nyq - 1e-6))
    p_49_51 = _bandpower(freqs, psd, 49.0, min(51.0, nyq - 1e-6)) if nyq > 52.0 else 0.0
    p_59_61 = _bandpower(freqs, psd, 59.0, min(61.0, nyq - 1e-6)) if nyq > 62.0 else 0.0

    line_ratio_50 = float(_clamp(_safe_ratio(p_49_51, p_5_40), 0.0, 1.0))
    line_ratio_60 = float(_clamp(_safe_ratio(p_59_61, p_5_40), 0.0, 1.0))

    # SQI base (igual filosofía que describiste)
    sqi = 0.15 + 0.85 * _clamp(ecg_ratio / 0.55, 0.0, 1.0)
    sqi *= (1.0 - _clamp(hf_ratio / 0.45, 0.0, 0.70))
    sqi *= (1.0 - _clamp(flat_frac / 0.40, 0.0, 0.85))
    sqi *= (1.0 - _clamp(clip_frac / 0.20, 0.0, 0.85))

    # Penalización por amplitud extrema (conservador)
    if amp_ptp < 0.05:
        sqi *= 0.65
        flags.append("SQI_LOW_AMPLITUDE")
    if amp_ptp > 8.0:
        sqi *= 0.70
        flags.append("SQI_VERY_HIGH_AMPLITUDE")

    # Penalización line noise (50/60)
    # Umbral práctico: si el tono es fuerte en relación a 5–40, penaliza
    line_thr = 0.12
    if line_ratio_50 >= line_thr or line_ratio_60 >= line_thr:
        sqi *= 0.70
        if line_ratio_50 >= line_ratio_60:
            flags.append("SQI_LINE_NOISE_50HZ")
        else:
            flags.append("SQI_LINE_NOISE_60HZ")

    sqi = float(_clamp(sqi, 0.0, 1.0))

    # Flags diagnósticos
    if flat_frac >= 0.40:
        flags.append("SQI_FLATLINE_LIKELY")
    if clip_frac >= 0.20:
        flags.append("SQI_CLIPPING_LIKELY")
    if hf_ratio >= 0.45:
        flags.append("SQI_HIGH_HF_NOISE")
    if ecg_ratio <= 0.20:
        flags.append("SQI_LOW_ECG_BAND")

    # Score (solo veto)
    if sqi < 0.10:
        score = -3
        flags.append("SQI_VETO_STRONG")
    elif sqi < 0.25:
        score = -2
        flags.append("SQI_VETO_MEDIUM")
    elif sqi < 0.35:
        score = -1
        flags.append("SQI_VETO_WEAK")
    else:
        score = 0

    # Confianza (calidad de decisión del SQI)
    conf = float(_clamp(30.0 + 70.0 * sqi, 0.0, 100.0))
    if w.size / float(fs) < 2.0:
        conf *= 0.85
        flags.append("SQI_SHORT_WINDOW_PENALTY")
    conf = float(_clamp(conf, 0.0, 100.0))

    return {
        "sqi": float(sqi),
        "score_sqi": int(score),          # -3..0
        "confidence": float(conf),        # 0..100
        "is_valid": True,
        "flags": flags,
        "metrics": {
            "fs": float(fs),
            "n_samples": int(w.size),
            "duration_sec": float(w.size / float(fs)),
            "amp_ptp_mv": float(amp_ptp),
            "amp_rms_mv": float(amp_rms),
            "flat_frac": float(flat_frac),
            "clip_frac": float(clip_frac),
            "dstd": float(dstd),
            "ecg_ratio_5_15_over_0p5_40": float(ecg_ratio),
            "hf_ratio_40_100_over_0p5_40": float(hf_ratio),
            "line_ratio_50hz_49_51_over_5_40": float(line_ratio_50),
            "line_ratio_60hz_59_61_over_5_40": float(line_ratio_60),
            "line_thr": float(line_thr),
        },
        "source": "welch" if _HAS_SCIPY else "fft_fallback",
    }
