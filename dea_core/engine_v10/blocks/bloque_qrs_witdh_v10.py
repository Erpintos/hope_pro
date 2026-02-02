#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bloque_qrs_witdh_v10.py

QRS WIDTH V10 – DUAL (HF + CLINICAL) + DEBUG

HF-width:
  - 5–25 Hz
  - Medición estable por "peak-centered expansion" sobre template HF abs()

Clinical-width:
  - 0.5–40 Hz
  - Medición POR LATIDO (midpoint prev <-> midpoint next) para evitar solape en HR alta
  - Envolvente Hilbert + baseline robusta
  - Ancho principal por ENERGÍA (p.ej. 90% área)
  - Fallback por umbral relativo

Debug:
  - Devuelve claves _debug_* para inspección

Nota:
  - Este bloque mide; el scoring es conservador (NARROW veta, WIDE empuja +1 “context-only”).
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, hilbert
from scipy.ndimage import gaussian_filter1d


# =============================================================================
# Utils
# =============================================================================
def _bandpass(ecg: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    x = np.asarray(ecg, dtype=float).ravel()
    if x.size == 0 or fs <= 0:
        return x

    nyq = 0.5 * fs
    low = low_hz / nyq
    high = high_hz / nyq
    if low <= 0 or high >= 1 or low >= high:
        return x

    try:
        b, a = butter(order, [low, high], btype="band")
        return filtfilt(b, a, x)
    except Exception:
        return x


def _preprocess_hf(ecg_window: np.ndarray, fs: int) -> np.ndarray:
    """HF-QRS: 5–25 Hz para anchoring y ancho HF."""
    w = np.asarray(ecg_window, dtype=float).ravel()
    if w.size == 0:
        return w
    w = w - np.median(w)
    return _bandpass(w, fs=float(fs), low_hz=5.0, high_hz=25.0, order=2)


def _preprocess_clinical(ecg_window: np.ndarray, fs: int) -> np.ndarray:
    """Banda clínica: 0.5–40 Hz para morfología global."""
    w = np.asarray(ecg_window, dtype=float).ravel()
    if w.size == 0:
        return w
    w = w - np.median(w)
    return _bandpass(w, fs=float(fs), low_hz=0.5, high_hz=40.0, order=2)


def _dynamic_half_window_hf(fs: int, lpm: Optional[float]) -> int:
    """Ventana HF alrededor del R (ms dependiente de HR)."""
    if lpm is None or not np.isfinite(lpm) or lpm <= 0:
        return int(0.150 * fs)
    if lpm >= 220:
        return int(0.120 * fs)
    if lpm >= 180:
        return int(0.140 * fs)
    if lpm <= 80:
        return int(0.200 * fs)
    return int(0.150 * fs)


def _confidence_from_components(n_complexes: int, cv: float, snr: float) -> float:
    if n_complexes >= 8:
        count = 1.0
    elif n_complexes >= 3:
        count = 0.3 + 0.7 * (n_complexes - 3) / 5.0
    else:
        count = 0.1

    var = max(0.0, 1.0 - min(float(cv), 1.0))
    snr_s = min(1.0, float(snr) / 5.0)
    return float(np.clip(0.4 * count + 0.3 * var + 0.3 * snr_s, 0.0, 1.0))


# =============================================================================
# HF width (peak-centered expansion)
# =============================================================================
def _measure_hf_width(template_hf_abs: np.ndarray, fs: int) -> Tuple[float, float, float]:
    """
    Retorna: (width_ms, snr, thr_factor_used)
    """
    t = np.asarray(template_hf_abs, dtype=float).ravel()
    if t.size < 10:
        return 0.0, 0.0, 0.0

    peak = float(np.max(t))
    med = float(np.median(t))
    if (peak - med) < 1e-6:
        return 0.0, 0.0, 0.0

    noise = float(np.median(np.abs(t - med)) + 1e-9)
    snr = float((peak - med) / noise)

    thr_factor = 0.25 if snr < 3.0 else 0.15
    thr = med + thr_factor * (peak - med)

    p = int(np.argmax(t))

    left = p
    while left > 0 and t[left] > thr:
        left -= 1

    right = p
    while right < t.size - 1 and t[right] > thr:
        right += 1

    width_samples = max(1, int(right - left))
    return float(width_samples / fs * 1000.0), snr, float(thr_factor)


# =============================================================================
# Clinical width (per-beat RR-bounded) – energy-first
# =============================================================================
def _clinical_width_from_segment(seg: np.ndarray, fs: int) -> Tuple[float, float, bool, float, float]:
    """
    seg: señal clínica (0.5–40 Hz) de un latido (midpoint prev <-> midpoint next)

    Retorna:
      (width_ms, thr_rel_used, touches_edge, w_thr_ms, w_area_ms)
    """
    x = np.asarray(seg, dtype=float).ravel()
    if x.size < int(0.06 * fs):  # <60 ms
        return 0.0, 0.0, False, 0.0, 0.0

    # baseline robusta ANTES de Hilbert
    x = x - float(np.percentile(x, 10))

    try:
        env = np.abs(hilbert(x))
    except Exception:
        env = np.abs(x)

    # suavizado ligero (~6ms)
    sigma = max(1.0, fs * 0.006)
    env = gaussian_filter1d(env, sigma=sigma)

    # baseline en envolvente (más agresiva)
    env = env - float(np.percentile(env, 20))
    env[env < 0.0] = 0.0

    peak = float(np.max(env))
    if peak <= 1e-9:
        return 0.0, 0.0, False, 0.0, 0.0

    seg_ms = float(x.size / fs * 1000.0)

    # threshold adaptativo suave por duración del segmento (proxy HR)
    # (estos valores son los que estabas usando en tus logs)
    if seg_ms < 250.0:
        thr_rel = 0.22
    elif seg_ms < 350.0:
        thr_rel = 0.20
    else:
        thr_rel = 0.30

    thr = float(thr_rel * peak)

    # --- ancho por UMBRAL (fallback / debug)
    mask = env > thr
    if not np.any(mask):
        return 0.0, float(thr_rel), False, 0.0, 0.0

    idx = np.where(mask)[0]
    onset, offset = int(idx[0]), int(idx[-1])

    touches_edge = (onset <= 1) or (offset >= env.size - 2)
    if touches_edge:
        # Si toca borde, este latido no es fiable (segmento mal recortado o solape)
        return 0.0, float(thr_rel), True, 0.0, 0.0

    w_thr_ms = float(max(1, offset - onset) / fs * 1000.0)

    # --- ancho por ENERGÍA (principal): 90% del área
    area = float(np.sum(env))
    w_area_ms = 0.0
    if area > 1e-9:
        c = np.cumsum(env) / area
        lo_q, hi_q = 0.05, 0.95  # 90% área
        i0 = int(np.searchsorted(c, lo_q))
        i1 = int(np.searchsorted(c, hi_q))
        if i1 > i0:
            w_area_ms = float(max(1, i1 - i0) / fs * 1000.0)

    # decisión final: energía manda; umbral es fallback
    w_ms = w_area_ms if w_area_ms > 0.0 else w_thr_ms
    return float(w_ms), float(thr_rel), False, float(w_thr_ms), float(w_area_ms)


# =============================================================================
# Motor dual
# =============================================================================
def _compute_qrs_width_dual(
    ecg_window: np.ndarray,
    fs: int,
    lpm: Optional[float],
    instability: Optional[float] = None,
    score_caos: Optional[float] = None,
) -> Dict[str, Any]:

    flags: List[str] = []
    debug: Dict[str, Any] = {}

    sig_hf = _preprocess_hf(ecg_window, fs)
    sig_cl = _preprocess_clinical(ecg_window, fs)
    abs_hf = np.abs(sig_hf)

    # picos HF (anchoring)
    height = np.percentile(abs_hf, 85)
    peaks, _ = find_peaks(abs_hf, height=height, distance=int(0.20 * fs))
    if peaks.size < 3:
        return dict(
            qrs_hf_width_ms=0.0,
            qrs_clinical_width_ms=0.0,
            qrs_width_ms=0.0,
            confidence=0.0,
            classification="UNCERTAIN",
            n_complexes=int(peaks.size),
            cv_width=0.0,
            snr_global=0.0,
            flags=["QRS_TOO_FEW_PEAKS"],
        )

    # refina centros R en HF (máximo local ±40ms)
    local_radius = int(0.04 * fs)
    r_list: List[int] = []
    for p in peaks:
        s0 = max(0, p - local_radius)
        s1 = min(abs_hf.size, p + local_radius)
        local = abs_hf[s0:s1]
        if local.size == 0:
            continue
        r_idx = s0 + int(np.argmax(local))
        r_list.append(r_idx)

    r = np.asarray(sorted(set(r_list)), dtype=int)
    if r.size < 3:
        return dict(
            qrs_hf_width_ms=0.0,
            qrs_clinical_width_ms=0.0,
            qrs_width_ms=0.0,
            confidence=0.0,
            classification="UNCERTAIN",
            n_complexes=int(r.size),
            cv_width=0.0,
            snr_global=0.0,
            flags=["QRS_TOO_FEW_VALID_BEATS"],
        )

    # -------------------------
    # HF snippets (ventana HF)
    # -------------------------
    half_hf = _dynamic_half_window_hf(fs, lpm)
    debug["_debug_half_hf_ms"] = float(half_hf / fs * 1000.0)

    if lpm is not None and np.isfinite(lpm) and lpm > 0:
        rr_ms = float(60000.0 / float(lpm))
        debug["_debug_rr_ms"] = rr_ms
        if lpm >= 180:
            flags.append("QRS_DYNAMIC_WINDOW_HIGH_HR")
    else:
        rr_ms = 0.0

    hf_snips: List[np.ndarray] = []
    for r_idx in r:
        if r_idx - half_hf < 0 or r_idx + half_hf >= abs_hf.size:
            continue
        seg = abs_hf[r_idx - half_hf : r_idx + half_hf].copy()
        seg = seg - float(np.percentile(seg, 10))
        seg[seg < 0.0] = 0.0
        hf_snips.append(seg)

    if len(hf_snips) < 3:
        return dict(
            qrs_hf_width_ms=0.0,
            qrs_clinical_width_ms=0.0,
            qrs_width_ms=0.0,
            confidence=0.0,
            classification="UNCERTAIN",
            n_complexes=len(hf_snips),
            cv_width=0.0,
            snr_global=0.0,
            flags=["QRS_TOO_FEW_VALID_BEATS_HF"],
        )

    tpl_hf = np.median(np.vstack(hf_snips), axis=0)
    hf_w, snr, thr_factor = _measure_hf_width(tpl_hf, fs)
    hf_w = float(np.clip(hf_w, 20.0, 300.0))

    debug["_debug_hf_thr_factor"] = float(thr_factor)

    # --------------------------------------------
    # Clinical width POR LATIDO (midpoints RR)
    # --------------------------------------------
    cl_widths: List[float] = []
    cl_thr_rels: List[float] = []
    cl_edge_hits = 0

    # (debug extra opcional)
    cl_w_thr_list: List[float] = []
    cl_w_area_list: List[float] = []

    for i, r_idx in enumerate(r):
        prev_r = r[i - 1] if i > 0 else None
        next_r = r[i + 1] if i < (r.size - 1) else None

        # límites por midpoint -> cero solape garantizado
        if prev_r is None:
            start = max(0, r_idx - int(0.25 * fs))
        else:
            start = int((prev_r + r_idx) // 2)

        if next_r is None:
            end = min(sig_cl.size, r_idx + int(0.25 * fs))
        else:
            end = int((r_idx + next_r) // 2)

        if end - start < int(0.10 * fs):  # <100ms descartamos
            continue

        seg_cl = sig_cl[start:end]
        w_ms, thr_rel, edge, w_thr_ms, w_area_ms = _clinical_width_from_segment(seg_cl, fs)
        if edge:
            cl_edge_hits += 1
            continue

        if 40.0 <= w_ms <= 350.0:
            cl_widths.append(float(w_ms))
            cl_thr_rels.append(float(thr_rel))
            cl_w_thr_list.append(float(w_thr_ms))
            cl_w_area_list.append(float(w_area_ms))

    debug["_debug_cl_edge_hits"] = int(cl_edge_hits)

    if len(cl_widths) >= 3:
        cl_w = float(np.median(np.asarray(cl_widths, dtype=float)))
        mean_w = float(np.mean(cl_widths))
        std_w = float(np.std(cl_widths))
        cv = float(std_w / mean_w) if mean_w > 0 else 1.0
        n_complexes = int(len(cl_widths))

        debug["_debug_cl_widths_count"] = int(len(cl_widths))
        debug["_debug_cl_widths_mean"] = float(mean_w)
        debug["_debug_cl_widths_std"] = float(std_w)
        debug["_debug_cl_thr_rel_median"] = float(np.median(np.asarray(cl_thr_rels, dtype=float)))

        # opcional: para inspección rápida (sin spamear arrays)
        if len(cl_w_thr_list) > 0:
            debug["_debug_cl_w_thr_mean"] = float(np.mean(cl_w_thr_list))
        if len(cl_w_area_list) > 0:
            debug["_debug_cl_w_area_mean"] = float(np.mean(cl_w_area_list))

    else:
        cl_w = 0.0
        cv = 0.0
        n_complexes = int(len(cl_widths))
        debug["_debug_cl_widths_count"] = int(len(cl_widths))
        debug["_debug_cl_thr_rel_median"] = float(np.median(cl_thr_rels) if cl_thr_rels else 0.0)

    conf = _confidence_from_components(n_complexes=n_complexes, cv=cv, snr=snr)

    # ancho final clínico (si existe) o HF como fallback diagnóstico
    if cl_w > 0.0:
        qrs_width = float(np.clip(cl_w, 40.0, 300.0))
    else:
        qrs_width = float(np.clip(hf_w, 40.0, 200.0))
        flags.append("QRS_CLINICAL_UNAVAILABLE_FALLBACK_HF")

    # guardarraíl RR (solo flag)
    if rr_ms > 0:
        ratio = float(qrs_width / rr_ms)
        debug["_debug_qrs_rr_ratio"] = ratio
        if ratio > 0.65:
            flags.append("QRS_WIDTH_OCCUPIES_RR")

    # clasificación basada en ancho FINAL (clínico manda si está)
    if conf < 0.35 or qrs_width <= 0.0:
        cls = "UNCERTAIN"
    elif qrs_width < 120.0:
        cls = "NARROW"
    elif qrs_width < 140.0:
        cls = "BORDERLINE"
    elif qrs_width < 160.0:
        cls = "WIDE"
    else:
        cls = "VERY_WIDE"

    out = dict(
        qrs_hf_width_ms=float(hf_w),
        qrs_clinical_width_ms=float(cl_w),
        qrs_width_ms=float(qrs_width),
        confidence=float(conf),
        classification=str(cls),
        n_complexes=int(n_complexes),
        cv_width=float(cv),
        snr_global=float(snr),
        flags=flags,
    )

    # inyecta debug
    for k, v in debug.items():
        out[k] = v

    return out


# =============================================================================
# Score (sin contexto)
# =============================================================================
def score_qrs_width_v10(qrs: Dict[str, Any]) -> Tuple[int, List[str]]:
    """
    Scoring conservador:
      - Si estamos en FALLBACK_HF (sin clínico), NUNCA vetamos por NARROW.
      - Si conf baja / uncertain -> neutro.
      - NARROW veta SOLO cuando hay condiciones clínicas razonables.
      - WIDE suma +1 pero CONTEXT_ONLY.
    """
    width = float(qrs.get("qrs_width_ms", 0.0))
    conf = float(qrs.get("confidence", 0.0))
    cls = str(qrs.get("classification", "UNCERTAIN"))
    base_flags = qrs.get("flags", [])
    base_flags = base_flags if isinstance(base_flags, list) else []

    # --- FIX: si estamos en fallback HF, no es clínicamente interpretable -> neutro
    if "QRS_CLINICAL_UNAVAILABLE_FALLBACK_HF" in base_flags:
        qrs["_debug_reason"] = "FALLBACK_HF_NEUTRAL"
        return 0, ["QRS_UNCERTAIN_FALLBACK_HF"]

    # Salida temprana por baja confianza / sin ancho / uncertain
    if conf < 0.35 or width <= 0.0 or cls == "UNCERTAIN":
        qrs["_debug_reason"] = "LOW_CONF_EARLY_EXIT"
        return 0, ["QRS_SCORE_LOW_CONFIDENCE"]

    # Scoring por clase
    if cls == "NARROW":
        return -2, ["QRS_NARROW_VETO"]
    if cls == "BORDERLINE":
        return 0, ["QRS_BORDERLINE_NEUTRAL"]

    return +1, ["QRS_WIDE_CONTEXT_ONLY"]



# =============================================================================
# Public block
# =============================================================================
def bloque_qrs_width_v10(
    ecg_window: np.ndarray,
    fs: int = 250,
    lpm: Optional[float] = None,
    instability: Optional[float] = None,
    score_caos: Optional[float] = None,
    amp_ptp_mv: Optional[float] = None,
) -> Dict[str, Any]:

    base = _compute_qrs_width_dual(
        ecg_window=ecg_window,
        fs=fs,
        lpm=lpm,
        instability=instability,
        score_caos=score_caos,
    )

    flags = list(base.get("flags", []))
    score, score_flags = score_qrs_width_v10(base)
    flags.extend(score_flags)

    out = dict(
        metric_name="qrs_width_v10",
        qrs_width_ms=float(base.get("qrs_width_ms", 0.0)),
        qrs_hf_width_ms=float(base.get("qrs_hf_width_ms", 0.0)),
        qrs_clinical_width_ms=float(base.get("qrs_clinical_width_ms", 0.0)),
        confidence=float(base.get("confidence", 0.0)),
        classification=str(base.get("classification", "UNCERTAIN")),
        score_width=int(score),
        n_complexes=int(base.get("n_complexes", 0)),
        cv_width=float(base.get("cv_width", 0.0)),
        snr_global=float(base.get("snr_global", 0.0)),
        flags=flags,
    )

    # passthrough debug keys
    for k, v in base.items():
        if isinstance(k, str) and k.startswith("_debug"):
            out[k] = v

    return out


# Export para el debug externo
_preprocess_ecg_for_qrs = _preprocess_hf