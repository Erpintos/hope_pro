#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bloque_caos_v10.py
BLOQUE CAOS V10.2 – ESCALA [-3..+3]
-----------------------------------
Mide irregularidad/caos compatible con FV/TV caótica vs ritmo organizado.

Entrada preferida:
    - rr_ms_valid: lista de RR (ms) válidos
    - sampen: Sample Entropy (opcional)
    - sdnn_ms: SDNN (ms, opcional)

Fallback:
    - Si no hay rr_ms_valid pero se pasa ecg + fs, intenta estimar RR simple.

Salida:
    - score_caos:     [-3..+3]   (para el cerebro)
    - score_caos_5:   [-5..+5]   (escala interna)
    - instability:    [0..1]     (0 = muy organizado, 1 = muy caótico)
    - confidence:     [0..100]   (confianza en la estimación)
    - flags:          lista de textos
    - metrics:        dict con sampen, sdnn, rr_len, etc.
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np

try:
    from scipy.signal import butter, filtfilt, find_peaks
    HAS_SCIPY = True
except ImportError:  # entorno mínimo
    HAS_SCIPY = False


# -----------------------------
# Utils básicos
# -----------------------------

def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _sdnn_ms_from_rr(rr_ms: List[float]) -> Optional[float]:
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    if rr.size < 4:
        return None
    return float(np.std(rr, ddof=1))


def _sampen_rr(rr_ms: List[float], m: int = 2) -> Optional[float]:
    rr = np.asarray(rr_ms, dtype=float)
    rr = rr[np.isfinite(rr)]
    n = rr.size
    if n < 10:
        return None

    sd = float(np.std(rr, ddof=1))
    if sd <= 1e-9:
        return 0.0
    r = 0.2 * sd

    def _phi(mm: int) -> float:
        cnt = 0
        tot = 0
        for i in range(n - mm):
            xi = rr[i : i + mm]
            for j in range(i + 1, n - mm):
                xj = rr[j : j + mm]
                if np.max(np.abs(xi - xj)) <= r:
                    cnt += 1
            tot += (n - mm - (i + 1))
        return float(cnt) / float(tot + 1e-12)

    phi_m = _phi(m)
    phi_m1 = _phi(m + 1)
    if phi_m <= 1e-12 or phi_m1 <= 1e-12:
        return 2.0

    se = -np.log((phi_m1 + 1e-12) / (phi_m + 1e-12))
    return float(_clamp(se, 0.0, 2.0))


# -----------------------------
# Scoring heurístico
# -----------------------------

def _score5_from_sampen(sampen: float) -> float:
    s = float(sampen)
    if s < 0.25:
        return -4.0
    if s < 0.45:
        return -2.5
    if s < 0.70:
        return -1.0
    if s < 1.00:
        return +1.0
    if s < 1.30:
        return +2.5
    return +4.0


def _score5_from_sdnn(sdnn_ms: float) -> float:
    s = float(sdnn_ms)
    if s < 8.0:
        return -4.0
    if s < 15.0:
        return -2.5
    if s < 30.0:
        return -0.5
    if s < 55.0:
        return +1.5
    if s < 90.0:
        return +2.5
    if s < 130.0:
        return +1.0
    return -1.0


def _score3_from_score5(score5: float) -> float:
    return float(_clamp(score5 * (3.0 / 5.0), -3.0, 3.0))


# -----------------------------
# Fallback: RR desde ECG (simple)
# -----------------------------

def _bandpass_ecg_for_rr(x: np.ndarray, fs: float, low: float = 5.0, high: float = 20.0, order: int = 2) -> np.ndarray:
    if not HAS_SCIPY or x.size < int(fs * 1.0) or fs <= 0:
        return x
    from scipy.signal import butter, filtfilt  # type: ignore

    nyq = 0.5 * fs
    low_n = max(low / nyq, 1e-4)
    high_n = min(high / nyq, 0.999)
    if low_n >= high_n:
        return x
    try:
        b, a = butter(order, [low_n, high_n], btype="band")
        return filtfilt(b, a, x)
    except Exception:
        return x


def _estimate_rr_from_ecg(ecg: np.ndarray, fs: float) -> List[float]:
    if not HAS_SCIPY or ecg is None or fs is None or fs <= 0:
        return []
    from scipy.signal import find_peaks  # type: ignore

    w = np.asarray(ecg, dtype=np.float32).ravel()
    if w.size < int(fs * 1.5):
        return []

    w_filt = _bandpass_ecg_for_rr(w, fs)
    env = np.abs(w_filt)
    thr = np.percentile(env, 70.0) * 0.7 if env.size > 0 else 0.0
    min_dist = int(0.24 * fs)

    try:
        peaks, _ = find_peaks(env, height=thr, distance=min_dist)
    except Exception:
        peaks = np.array([], dtype=int)

    if peaks.size < 2:
        return []

    rr_ms_all = 1000.0 * np.diff(peaks).astype(np.float32) / float(fs)
    mask = (rr_ms_all >= 200.0) & (rr_ms_all <= 2000.0) & np.isfinite(rr_ms_all)
    rr_ms_valid = rr_ms_all[mask].tolist()
    return rr_ms_valid


# -----------------------------
# Núcleo de cálculo de caos
# -----------------------------

def compute_caos_block_v10(
    sampen: Optional[float] = None,
    sdnn_ms: Optional[float] = None,
    rr_ms_valid: Optional[List[float]] = None,
) -> Dict[str, Any]:
    flags: List[str] = []
    s_in = _safe_float(sampen)
    sd_in = _safe_float(sdnn_ms)
    rr_len = int(len(rr_ms_valid)) if rr_ms_valid is not None else 0

    if sd_in is None and rr_ms_valid is not None:
        sd_in = _sdnn_ms_from_rr(rr_ms_valid)
        if sd_in is not None:
            flags.append("CAOS_SDNN_FROM_RR")

    if s_in is None and rr_ms_valid is not None:
        s_in = _sampen_rr(rr_ms_valid, m=2)
        if s_in is not None:
            flags.append("CAOS_SAMPEN_FROM_RR")

    if s_in is None and sd_in is None:
        return {
            "score_caos": 0.0,
            "score_caos_5": 0.0,
            "instability": 0.0,
            "confidence": 0.0,
            "flags": ["CAOS_NO_INPUTS"],
            "metrics": {
                "sampen": None,
                "sdnn_ms": None,
                "rr_len": rr_len,
                "part_sampen_5": None,
                "part_sdnn_5": None,
                "weights": {"sampen": 0.0, "sdnn": 0.0},
            },
        }

    part_sampen_5 = _score5_from_sampen(s_in) if s_in is not None else None
    part_sdnn_5 = _score5_from_sdnn(sd_in) if sd_in is not None else None

    w_sampen = 0.65 if part_sampen_5 is not None else 0.0
    w_sdnn = 0.35 if part_sdnn_5 is not None else 0.0
    w_sum = w_sampen + w_sdnn
    if w_sum <= 1e-9:
        w_sampen, w_sdnn, w_sum = 1.0, 0.0, 1.0

    raw5 = 0.0
    if part_sampen_5 is not None:
        raw5 += w_sampen * float(part_sampen_5)
    if part_sdnn_5 is not None:
        raw5 += w_sdnn * float(part_sdnn_5)

    score5 = float(_clamp(raw5 / w_sum, -5.0, 5.0))
    score3 = _score3_from_score5(score5)
    instability = float(_clamp((score5 + 5.0) / 10.0, 0.0, 1.0))

    conf = 70.0
    if rr_ms_valid is not None:
        conf += _clamp(rr_len / 30.0, 0.0, 1.0) * 25.0
    else:
        conf -= 10.0
    if s_in is None:
        conf -= 20.0
        flags.append("CAOS_NO_SAMPEN")
    if sd_in is None:
        conf -= 10.0
        flags.append("CAOS_NO_SDNN")
    conf = float(_clamp(conf, 0.0, 98.0))

    if s_in is not None and s_in >= 1.2:
        flags.append("CAOS_HIGH_SAMPEN")
    if sd_in is not None and sd_in < 15.0:
        flags.append("CAOS_METRONOMIC_SDNN_LOW")
    if sd_in is not None and sd_in > 130.0:
        flags.append("CAOS_EXTREME_SDNN_POSSIBLE_ARTIFACT")

    return {
        "score_caos": float(score3),
        "score_caos_5": float(score5),
        "instability": float(instability),
        "confidence": float(conf),
        "flags": flags,
        "metrics": {
            "sampen": float(s_in) if s_in is not None else None,
            "sdnn_ms": float(sd_in) if sd_in is not None else None,
            "rr_len": rr_len,
            "part_sampen_5": float(part_sampen_5) if part_sampen_5 is not None else None,
            "part_sdnn_5": float(part_sdnn_5) if part_sdnn_5 is not None else None,
            "weights": {
                "sampen": float(w_sampen / w_sum),
                "sdnn": float(w_sdnn / w_sum),
            },
        },
    }


# -----------------------------
# API pública para el runner / cerebro
# -----------------------------

def score_caos_v10(
    ecg_window: Optional[np.ndarray],
    fs_ecg: Optional[float],
    rr_ms_valid: Optional[List[float]] = None,
    sampen: Optional[float] = None,
    sdnn_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Wrapper principal:
      - Si vienen rr_ms_valid / sampen / sdnn_ms, se usan directamente.
      - Si no, intenta estimar RR desde ECG (si hay SciPy) y calcula caos.
    """
    rr_local: List[float] = rr_ms_valid[:] if rr_ms_valid is not None else []

    if not rr_local and ecg_window is not None and fs_ecg is not None and fs_ecg > 0:
        rr_local = _estimate_rr_from_ecg(ecg_window, float(fs_ecg))

    return compute_caos_block_v10(
        sampen=sampen,
        sdnn_ms=sdnn_ms,
        rr_ms_valid=rr_local if rr_local else None,
    )