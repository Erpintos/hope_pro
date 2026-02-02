# ============================================================
# BLOQUE IMPEDANCIA V10.1  - COMPLETO Y AUTÓNOMO
#   Objetivo:
#     - Contacto / Lead-off (impedancia alta o inestable)
#     - Movimiento / parches mal pegados (variabilidad + transitorios)
#     - CPR detectado (oscilación fuerte 1.0–3.0 Hz típica compresiones)
#
#   Salida:
#     - score_impedance: [-3..0] (SOLO VETO / calidad)
#     - contact_state: GOOD / DEGRADED / LEAD_OFF / UNKNOWN
#     - motion_detected: bool
#     - cpr_detected: bool
#     - confidence: 0..100
#     - flags + métricas
#
#   Unidades:
#     - imp_window debe venir ya en Ohmios (Ω) o unidad proporcional estable.
#       Si está en ADC counts, NO uses este bloque así.
# ============================================================

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import welch


# -----------------------------
# Helpers
# -----------------------------

def _ensure_1d(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)

def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))

def _safe_ratio(num: float, den: float, eps: float = 1e-12) -> float:
    if not np.isfinite(num) or not np.isfinite(den) or den <= 0:
        return 0.0
    return float(num / (den + eps))

def _bandpower_welch(x: np.ndarray, fs: float, f_lo: float, f_hi: float) -> float:
    if x.size < int(max(128, fs * 1.0)):
        return 0.0
    x = x - np.median(x)
    nperseg = int(min(max(256, fs * 2), x.size))
    if nperseg < 128:
        return 0.0
    freqs, psd = welch(
        x,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
    )
    if freqs.size == 0:
        return 0.0
    m = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(m):
        return 0.0
    return float(np.trapz(psd[m], freqs[m]))

def _count_transients(x: np.ndarray, fs: float, k_mad: float = 10.0, min_sep_s: float = 0.20) -> int:
    """
    Cuenta transitorios por derivada extrema (impedancia pegando saltos).
    """
    if x.size < int(max(64, fs * 0.8)):
        return 0
    d = np.diff(x) * float(fs)
    if d.size == 0:
        return 0
    mad = np.median(np.abs(d - np.median(d))) + 1e-9
    thr = k_mad * mad
    idx = np.where(np.abs(d) > thr)[0]
    if idx.size == 0:
        return 0
    min_sep = int(max(1, min_sep_s * fs))
    count = 1
    last = int(idx[0])
    for j in idx[1:]:
        if int(j) - last >= min_sep:
            count += 1
            last = int(j)
    return int(count)

# -----------------------------
# Core metrics
# -----------------------------

def compute_impedance_metrics(
    imp_window: np.ndarray,
    fs_imp: float,
) -> Dict[str, float]:
    """
    Métricas robustas para impedancia:
      - median_ohm: mediana (Ω)
      - iqr_ohm: IQR (Ω)
      - cv_robust: iqr / |median|
      - rms_detrended: RMS de (x - mediana)
      - transient_count: saltos
      - cpr_ratio: P(1–3Hz)/P(0.1–10Hz)
      - motion_ratio: P(0.3–8Hz)/P(0.1–10Hz) (movimiento general)
    """
    x = _ensure_1d(imp_window)
    x = x[np.isfinite(x)]

    if x.size == 0 or fs_imp <= 0:
        return {
            "median_ohm": np.nan,
            "iqr_ohm": np.nan,
            "cv_robust": np.nan,
            "rms_detrended": np.nan,
            "transient_count": 0.0,
            "cpr_ratio": np.nan,
            "motion_ratio": np.nan,
        }

    med = float(np.median(x))
    q75, q25 = np.percentile(x, [75, 25])
    iqr = float(max(0.0, q75 - q25))
    cv = float(iqr / (abs(med) + 1e-9))
    rms = float(np.sqrt(np.mean((x - med) ** 2)))

    trans = float(_count_transients(x, fs_imp))

    # Bandpowers sobre impedancia (la impedancia suele ser lenta)
    p_total = _bandpower_welch(x, fs_imp, 0.1, 10.0)
    p_cpr   = _bandpower_welch(x, fs_imp, 1.0, 3.0)

    # ✅ motion: energía rápida vs lenta (evita ratio ~1 constante)
    p_lo = _bandpower_welch(x, fs_imp, 0.1, 2.0)
    p_hi = _bandpower_welch(x, fs_imp, 2.0, 8.0)

    cpr_ratio = float(_safe_ratio(p_cpr, p_total))
    motion_ratio = float(_safe_ratio(p_hi, p_lo))

    return {
        "median_ohm": med,
        "iqr_ohm": iqr,
        "cv_robust": cv,
        "rms_detrended": rms,
        "transient_count": trans,
        "cpr_ratio": cpr_ratio,
        "motion_ratio": motion_ratio,
    }


# -----------------------------
# Tables / rules (VETO only)
# -----------------------------

def _contact_state_from_level(median_ohm: float) -> str:
    """
    OJO: los umbrales exactos dependen de tu hardware/medida.
    Esto es un default razonable (y conservador).
    """
    if median_ohm is None or not np.isfinite(median_ohm):
        return "UNKNOWN"
    if median_ohm >= 3000.0:
        return "LEAD_OFF"
    if median_ohm >= 1500.0:
        return "DEGRADED"
    return "GOOD"

def _score_impedance_veto(
    contact_state: str,
    cv_robust: float,
    transient_count: float,
    motion_ratio: float,
    cpr_detected: bool,
) -> int:
    """
    score_impedance SOLO VETA [-3..0]:
      - LEAD_OFF -> -3
      - DEGRADED + inestable -> -2
      - mucho movimiento/transitorios -> -1/-2
      - CPR detectado NO es “malo”, pero invalida algunos bloques (lo dejamos -1 suave).
    """
    # Lead-off manda
    if contact_state == "LEAD_OFF":
        return -3

    score = 0

    # Contacto degradado
    if contact_state == "DEGRADED":
        score = min(score, -1)
        if np.isfinite(cv_robust) and cv_robust > 0.25:
            score = min(score, -2)

    # Inestabilidad por movimiento / saltos
    if np.isfinite(cv_robust) and cv_robust > 0.35:
        score = min(score, -2)

    if np.isfinite(transient_count) and transient_count >= 4:
        score = min(score, -2)
    elif np.isfinite(transient_count) and transient_count >= 2:
        score = min(score, -1)

    if np.isfinite(motion_ratio) and motion_ratio > 0.65:
        score = min(score, -2)
    elif np.isfinite(motion_ratio) and motion_ratio > 0.45:
        score = min(score, -1)

    # CPR detectado: contexto especial (no “ruido”, pero afecta mediciones)
    if cpr_detected:
        score = min(score, -1)

    return int(_clamp(score, -3, 0))


def _confidence_impedance(
    contact_state: str,
    cv_robust: float,
    transient_count: float,
    fs_imp: float,
    n_samples: int,
    cpr_detected: bool,
) -> float:
    """
    Confianza 0..100:
      - baja si ventana corta o fs bajo
      - baja si UNKNOWN
      - baja si muy inestable (porque el diagnóstico de “qué pasa” es menos preciso)
    """
    conf = 92.0

    dur = (n_samples / fs_imp) if fs_imp > 0 else 0.0
    if dur < 1.0:
        conf *= 0.60
    elif dur < 2.0:
        conf *= 0.80

    if contact_state == "UNKNOWN":
        conf *= 0.60
    elif contact_state == "LEAD_OFF":
        conf *= 0.90  # diagnóstico claro, pero “confianza” de calidad de señal es mala

    if np.isfinite(cv_robust) and cv_robust > 0.35:
        conf *= 0.80

    if np.isfinite(transient_count) and transient_count >= 4:
        conf *= 0.75

    if cpr_detected:
        conf *= 0.90  # diagnóstico suele ser bastante claro

    return float(np.clip(conf, 0.0, 100.0))


def _impact_from_score(score_impedance: int, contact_state: str, cpr_detected: bool) -> str:
    if contact_state == "LEAD_OFF":
        return "CRITICAL"
    if score_impedance <= -2:
        return "HIGH"
    if cpr_detected:
        return "MEDIUM"
    if score_impedance == -1:
        return "MEDIUM"
    return "LOW"


# -----------------------------
# Main block
# -----------------------------

def bloque_impedancia_v10_1(
    imp_window: np.ndarray,
    fs_imp: float,
) -> Dict[str, Any]:
    """
    BLOQUE IMPEDANCIA V10.1

    Devuelve:
      {
        "contact_state": "GOOD|DEGRADED|LEAD_OFF|UNKNOWN",
        "motion_detected": bool,
        "cpr_detected": bool,
        "score_impedance": int [-3..0],
        "confidence": float 0..100,
        "clinical_impact": "LOW|MEDIUM|HIGH|CRITICAL",
        "flags": [...],
        "metrics": {...}
      }
    """
    flags: List[str] = []

    x = _ensure_1d(imp_window)
    x = x[np.isfinite(x)]

    if fs_imp is None or fs_imp <= 0 or x.size < int(max(64, fs_imp * 0.8)):
        return {
            "contact_state": "UNKNOWN",
            "motion_detected": False,
            "cpr_detected": False,
            "score_impedance": 0,
            "confidence": 0.0,
            "clinical_impact": "LOW",
            "flags": ["IMP_TOO_SHORT_OR_INVALID_FS"],
            "metrics": {},
        }

    m = compute_impedance_metrics(x, fs_imp)

    contact_state = _contact_state_from_level(m.get("median_ohm", np.nan))
    if contact_state == "LEAD_OFF":
        flags.append("IMP_LEAD_OFF")
    elif contact_state == "DEGRADED":
        flags.append("IMP_CONTACT_DEGRADED")
    elif contact_state == "GOOD":
        flags.append("IMP_CONTACT_GOOD")
    else:
        flags.append("IMP_CONTACT_UNKNOWN")

    # CPR detection (ratio fuerte 1–3 Hz)
    cpr_ratio = float(m.get("cpr_ratio", 0.0))
    cpr_detected = bool(np.isfinite(cpr_ratio) and cpr_ratio >= 0.35)
    if cpr_detected:
        flags.append("IMP_CPR_DETECTED")

    # Motion detection (ratio movimiento) + transitorios
    motion_ratio = float(m.get("motion_ratio", 0.0))
    transients = float(m.get("transient_count", 0.0))
    # ✅ motion = transitorios o ratio alto SOLO si NO estamos en contacto degradado/lead-off
    motion_detected = bool(
        (np.isfinite(transients) and transients >= 3.0) or
        (contact_state == "GOOD" and np.isfinite(motion_ratio) and motion_ratio >= 1.20)
    )
    if motion_detected:
        flags.append("IMP_MOTION_DETECTED")

    # Flags extra por inestabilidad
    cv = float(m.get("cv_robust", 0.0))
    if np.isfinite(cv) and cv > 0.35:
        flags.append("IMP_HIGH_VARIABILITY")

    # Score (VETO only)
    score_imp = _score_impedance_veto(
        contact_state=contact_state,
        cv_robust=cv,
        transient_count=transients,
        motion_ratio=motion_ratio,
        cpr_detected=cpr_detected,
    )

    # Confianza + impacto
    conf = _confidence_impedance(
        contact_state=contact_state,
        cv_robust=cv,
        transient_count=transients,
        fs_imp=fs_imp,
        n_samples=int(x.size),
        cpr_detected=cpr_detected,
    )
    impact = _impact_from_score(score_imp, contact_state, cpr_detected)

    # Recomendación simple (para logs)
    recommendation = "OK"
    if contact_state == "LEAD_OFF":
        recommendation = "CHECK_PADS_LEAD_OFF"
    elif contact_state == "DEGRADED":
        recommendation = "IMPROVE_CONTACT"
    elif cpr_detected:
        recommendation = "CPR_MODE_CONTEXT"
    elif motion_detected:
        recommendation = "REDUCE_MOTION"

    return {
        "contact_state": contact_state,
        "motion_detected": bool(motion_detected),
        "cpr_detected": bool(cpr_detected),
        "score_impedance": int(score_imp),     # [-3..0]
        "confidence": float(conf),             # 0..100
        "clinical_impact": str(impact),
        "flags": flags,
        "metrics": {
            **m,
            "fs_imp": float(fs_imp),
            "n_samples": int(x.size),
            "duration_sec": float(x.size / fs_imp),
        },
        "details": {
            "recommendation": recommendation,
        },
    }
