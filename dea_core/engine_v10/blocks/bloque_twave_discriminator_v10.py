# ==============================================================================
# 14. T-WAVE DISCRIMINATOR V10.2  (Anti-Doble Conteo)
# - Detecta sospecha de doble conteo R/T (T gigante, hiperK, repolarización precoz)
# - NO decide shock: devuelve flags + peaks_filtered recomendados
# - Mejoras incluidas:
#    (A) Amplitude alternation (suave, solo sube confianza)
#    (B) Historial temporal (2 de 3 ventanas) para robustez
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Dict, Any, List, Optional
import numpy as np


# -----------------------------
# Historial (persistencia)
# -----------------------------
@dataclass
class TwaveSuspicionTracker:
    """
    Mantiene historial de sospecha en últimas N ventanas.
    Regla por defecto: si >=2 de 3 son True => PERSISTENT.
    """
    window: int = 3
    trigger_k: int = 2

    def __post_init__(self):
        self.buf = deque(maxlen=self.window)

    def update(self, suspicion: bool) -> Dict[str, Any]:
        self.buf.append(bool(suspicion))
        true_cnt = int(sum(self.buf))
        persistent = (len(self.buf) == self.window) and (true_cnt >= self.trigger_k)
        return {
            "history_len": len(self.buf),
            "true_count": true_cnt,
            "persistent": bool(persistent),
            "history": list(self.buf),
        }


# -----------------------------
# Helpers
# -----------------------------
def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _safe_median(x: np.ndarray, default: float = 0.0) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float(default)
    return float(np.median(x))


def _compute_peak_steepness(w: np.ndarray, fs: float, peaks: List[int], win_ms: float = 40.0) -> np.ndarray:
    """
    Steepness = max(|dw/dt|) cerca del pico (slope absoluto)
    """
    w = np.asarray(w, dtype=float).flatten()
    dw = np.diff(w)
    win = int((win_ms / 1000.0) * fs)
    win = max(2, win)

    out = []
    for p in peaks:
        p = int(p)
        a = max(0, p - win)
        b = min(dw.size, p + win)
        if a < b:
            out.append(float(np.max(np.abs(dw[a:b]))))
        else:
            out.append(0.0)
    return np.asarray(out, dtype=float)


def _peak_skewness_local(w: np.ndarray, peak_idx: int, win: int) -> float:
    """
    Skewness local (asimetría estadística) alrededor del pico.
    Feature suave (R y T suelen diferir).
    """
    w = np.asarray(w, dtype=float).flatten()
    a = max(0, peak_idx - win)
    b = min(w.size, peak_idx + win)
    seg = w[a:b]
    seg = seg[np.isfinite(seg)]
    if seg.size < 12:
        return 0.0
    m = float(np.mean(seg))
    s = float(np.std(seg))
    if s <= 1e-9:
        return 0.0
    skew = float(np.mean((seg - m) ** 3) / (s ** 3 + 1e-9))
    return float(abs(skew))


def _amplitude_alternation_ratio(w: np.ndarray, peaks: List[int]) -> float:
    """
    Alternancia de amplitud entre picos pares/impares (0..~1).
    OJO: evidencia suave (solo sube confianza).
    """
    w = np.asarray(w, dtype=float).flatten()
    p = np.asarray(peaks, dtype=int)
    p = p[(p >= 0) & (p < w.size)]
    if p.size < 6:
        return 0.0

    amps = np.abs(w[p])
    med_all = _safe_median(amps, default=0.0)
    if med_all <= 1e-9:
        return 0.0

    odds = amps[0::2]
    evens = amps[1::2]
    alt = abs(_safe_median(odds) - _safe_median(evens)) / (med_all + 1e-9)
    return float(_clamp(alt, 0.0, 1.0))


def _rr_intervals_ms(peaks: List[int], fs: float) -> np.ndarray:
    p = np.asarray(peaks, dtype=int)
    if p.size < 3:
        return np.array([], dtype=float)
    rr = np.diff(p) / float(fs) * 1000.0
    rr = rr[np.isfinite(rr)]
    return rr


def _is_bigeminy_like(rr_ms: np.ndarray, steep: np.ndarray) -> bool:
    """
    Anti-falso-positivo:
    - Bigeminismo real: ambos grupos (odd/even) con steepness alto y similar
    - Doble conteo: alterna steep alto/bajo => diferencia grande
    """
    if rr_ms.size < 4 or steep.size < 6:
        return False
    odd = steep[0::2]
    even = steep[1::2]
    m1 = _safe_median(odd)
    m2 = _safe_median(even)
    denom = max(m1, m2, 1e-9)
    steep_alternation = abs(m1 - m2) / denom
    return bool(steep_alternation < 0.30)


# -----------------------------
# API PRINCIPAL
# -----------------------------
def compute_twave_discriminator_v10_2(
    ecg_window: np.ndarray,
    fs: float,
    peaks_indices: List[int],
    tracker: Optional[TwaveSuspicionTracker] = None,
    template_qrs: Optional[np.ndarray] = None,  # hook futuro (no usado aún)
) -> Dict[str, Any]:
    flags: List[str] = []

    w = np.asarray(ecg_window, dtype=float).flatten()
    if w.size < int(fs * 2):
        return {
            "suspicion_double_count": False,
            "persistent_suspicion": False,
            "score_twave_veto": 0.0,
            "peaks_filtered": peaks_indices,
            "confidence": 0.0,
            "flags": ["TW_INSUFFICIENT_WINDOW"],
            "metrics": {},
        }

    peaks = [int(p) for p in peaks_indices if p is not None and 0 <= int(p) < w.size]
    if len(peaks) < 6:
        return {
            "suspicion_double_count": False,
            "persistent_suspicion": False,
            "score_twave_veto": 0.0,
            "peaks_filtered": peaks,
            "confidence": 0.0,
            "flags": ["TW_TOO_FEW_PEAKS"],
            "metrics": {"n_peaks": len(peaks)},
        }

    steep = _compute_peak_steepness(w, fs, peaks, win_ms=40.0)
    rr_ms = _rr_intervals_ms(peaks, fs)

    rr_med = _safe_median(rr_ms, default=0.0)
    if rr_med <= 1e-6:
        return {
            "suspicion_double_count": False,
            "persistent_suspicion": False,
            "score_twave_veto": 0.0,
            "peaks_filtered": peaks,
            "confidence": 0.0,
            "flags": ["TW_BAD_RR"],
            "metrics": {},
        }

    rr_short_frac = float(np.mean(rr_ms < (0.65 * rr_med))) if rr_ms.size > 0 else 0.0

    drr = np.diff(rr_ms) if rr_ms.size >= 3 else np.array([], dtype=float)
    rr_alt = float(np.mean(np.sign(drr[1:]) != np.sign(drr[:-1]))) if drr.size >= 2 else 0.0

    odd = steep[0::2]
    even = steep[1::2]
    m_odd = _safe_median(odd)
    m_even = _safe_median(even)
    denom = max(m_odd, m_even, 1e-9)
    steep_alt = float(abs(m_odd - m_even) / denom)

    win_sk = int(0.08 * fs)  # ±80ms
    skews = np.array([_peak_skewness_local(w, p, win_sk) for p in peaks], dtype=float)
    sk_odd = _safe_median(skews[0::2])
    sk_even = _safe_median(skews[1::2])
    skew_alt = float(abs(sk_odd - sk_even) / max(sk_odd, sk_even, 1e-9))

    amp_alt = _amplitude_alternation_ratio(w, peaks)

    # Anti-FP bigeminismo
    if _is_bigeminy_like(rr_ms, steep):
        flags.append("TW_BIGEMINY_LIKE_PATTERN")
        suspicion = False
        base_conf = 70.0
        score_veto = 0.0
        peaks_filtered = peaks
    else:
        suspicion = bool((rr_alt > 0.40) and (rr_short_frac > 0.35) and (steep_alt > 0.55))

        raw = 0.0
        raw += _clamp((rr_alt - 0.40) / 0.60, 0.0, 1.0) * 0.8
        raw += _clamp((steep_alt - 0.55) / 0.45, 0.0, 1.0) * 0.9
        raw += _clamp(amp_alt / 0.6, 0.0, 1.0) * 0.2
        raw += _clamp(skew_alt / 0.6, 0.0, 1.0) * 0.1

        score_veto = float(_clamp(raw * 2.0, 0.0, 2.0))

        base_conf = 60.0
        base_conf += 15.0 * _clamp(rr_alt, 0.0, 1.0)
        base_conf += 15.0 * _clamp(steep_alt, 0.0, 1.0)
        base_conf += 5.0 * _clamp(amp_alt, 0.0, 1.0)
        base_conf += 5.0 * _clamp(skew_alt, 0.0, 1.0)
        base_conf = float(_clamp(base_conf, 0.0, 95.0))

        keep_odds = (m_odd >= m_even)
        peaks_filtered = peaks[0::2] if keep_odds else peaks[1::2]

        if suspicion:
            flags.append("TW_SUSPECT_DOUBLE_COUNT")
        if amp_alt > 0.35:
            flags.append("TW_AMPLITUDE_ALTERNATION_SUPPORT")
        if skew_alt > 0.25:
            flags.append("TW_SKEWNESS_ALTERNATION_SUPPORT")

    # Historial 2/3
    persistent = False
    hist_info = None
    if tracker is not None:
        hist_info = tracker.update(bool(suspicion))
        persistent = bool(hist_info["persistent"])
        if persistent:
            flags.append("TW_PERSISTENT_SUSPICION_2OF3")
            score_veto = float(_clamp(score_veto + 0.3, 0.0, 2.0))
            base_conf = float(_clamp(base_conf + 5.0, 0.0, 98.0))

    out = {
        "suspicion_double_count": bool(suspicion),
        "persistent_suspicion": bool(persistent),
        "score_twave_veto": float(score_veto),
        "confidence": float(base_conf),
        "peaks_filtered": [int(p) for p in peaks_filtered],
        "flags": flags,
        "metrics": {
            "n_peaks": int(len(peaks)),
            "rr_median_ms": float(rr_med),
            "rr_short_frac": float(rr_short_frac),
            "rr_alt": float(rr_alt),
            "steep_alt": float(steep_alt),
            "amp_alternation": float(amp_alt),
            "skew_alt": float(skew_alt),
        },
    }
    if hist_info is not None:
        out["history"] = hist_info
    return out


# Wrapper CANÓNICO (para que tus imports no cambien)
def compute_twave_discriminator_v10(
    ecg_window: np.ndarray,
    fs: float,
    peaks_indices: List[int],
    tracker: Optional[TwaveSuspicionTracker] = None,
    template_qrs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    return compute_twave_discriminator_v10_2(
        ecg_window=ecg_window,
        fs=fs,
        peaks_indices=peaks_indices,
        tracker=tracker,
        template_qrs=template_qrs,
    )