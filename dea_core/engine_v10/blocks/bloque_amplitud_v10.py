# ==============================================================================
# BLOQUE AMPLITUD V10 (mV)  - completo y listo para cerebro
#   - Métricas robustas: P95-P5, IQR, RMS
#   - Ruido simple (MAD) y SNR aproximado
#   - Score_amp_mv (-3..+1) + confidence (0..100)
#   - Flags clínicos: posible asistolia/lead-off, artefacto, ventana corta
# ==============================================================================

from __future__ import annotations
from typing import Optional, Dict, Any, List
import numpy as np


# -----------------------------
# Helpers
# -----------------------------
def _ensure_1d(x: np.ndarray) -> np.ndarray:
    w = np.asarray(x, dtype=float)
    return w.reshape(-1)


def _empty_amp_output(flags: List[str]) -> Dict[str, Any]:
    return {
        "amp_ptp_mv": 0.0,
        "amp_iqr_mv": 0.0,
        "amp_rms_mv": 0.0,
        "amp_median_mv": 0.0,
        "noise_mad_mv": 0.0,
        "snr_ptp": 0.0,
        "score_amp_mv": 0,
        "confidence": 0.0,
        "is_valid": False,
        "flags": flags,
        "n_samples": 0,
        "window_duration_sec": 0.0,
        "percentiles_raw": {"P5": 0.0, "P25": 0.0, "P50": 0.0, "P75": 0.0, "P95": 0.0},
        "clinical_interpretation": "Sin datos válidos para amplitud.",
    }


def _compute_robust_percentiles(w: np.ndarray, percentiles: List[float]) -> Dict[float, float]:
    vals = np.percentile(w, percentiles)
    return {float(p): float(v) for p, v in zip(percentiles, vals)}


def _compute_rms_centered(w: np.ndarray, center: str = "median") -> float:
    if w.size == 0:
        return 0.0
    c = np.median(w) if center == "median" else np.mean(w)
    x = w - c
    return float(np.sqrt(np.mean(x * x)))


def _mad(w: np.ndarray) -> float:
    """MAD (median absolute deviation), robusto."""
    if w.size == 0:
        return 0.0
    m = np.median(w)
    return float(np.median(np.abs(w - m)))


# -----------------------------
# Tabla (implícita) -> score
# -----------------------------
def score_amp_from_ptp_mv(amp_ptp_mv: float) -> int:
    """
    Score amplitud V10 (mV) basado en el análisis:
      < 0.08  -> -3 (muy baja)
      0.08-0.15 -> -2
      0.15-0.25 -> -1
      0.25-1.50 ->  0 (normal, neutro)
      > 1.50 -> +1 (alta: TV grande o artefacto; suma poco)
    """
    if amp_ptp_mv is None or not np.isfinite(amp_ptp_mv) or amp_ptp_mv < 0:
        return 0

    v = float(amp_ptp_mv)
    if v < 0.08:
        return -3
    elif v < 0.15:
        return -2
    elif v < 0.25:
        return -1
    elif v <= 1.50:
        return 0
    else:
        return +1


# -----------------------------
# Bloque principal
# -----------------------------
def bloque_amplitud_v10(
    ecg_window: np.ndarray,
    fs: Optional[float] = None,
) -> Dict[str, Any]:
    """
    BLOQUE AMPLITUD V10 (mV):
      - NO convierte unidades (asume mV real, como me confirmaste).
      - Devuelve métricas + score_amp_mv + confidence + flags.
    """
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

    # Percentiles robustos
    percentiles_list = [5.0, 25.0, 50.0, 75.0, 95.0]
    perc = _compute_robust_percentiles(w_clean, percentiles_list)
    p5, p25, p50, p75, p95 = perc[5.0], perc[25.0], perc[50.0], perc[75.0], perc[95.0]

    # Métricas
    amp_ptp_mv = max(0.0, p95 - p5)
    amp_iqr_mv = max(0.0, p75 - p25)
    amp_median_mv = float(p50)
    amp_rms_mv = _compute_rms_centered(w_clean, "median")

    # Ruido y SNR simple
    noise_mad_mv = _mad(w_clean) + 1e-9
    snr_ptp = float(amp_ptp_mv / noise_mad_mv)

    # Validación mínima
    is_valid = (
        w_clean.size >= 10 and
        np.isfinite(amp_ptp_mv) and
        np.isfinite(amp_iqr_mv) and
        np.isfinite(amp_rms_mv)
    )
    if not is_valid:
        flags.append("AMP_GLOBAL_INVALID")

    # Flags clínicos útiles
    if amp_ptp_mv < 1e-6:
        flags.append("AMP_NEARLY_FLAT_SIGNAL")

    # Posible asistolia/lead-off (confirmar luego con SQI/impedancia)
    if amp_ptp_mv < 0.05:
        flags.append("AMP_POSSIBLE_ASYSTOLE_OR_LEAD_OFF")

    # Posible artefacto/golpe (amplitud exagerada)
    if amp_ptp_mv > 2.0:
        flags.append("AMP_VERY_HIGH_POSSIBLE_ARTEFACT")

    # Si PTP es muy alto pero IQR es normal → probable artefacto puntual
    if (amp_ptp_mv > 2.0 and amp_iqr_mv < 0.5):
        flags.append("AMP_METRICS_MISMATCH_POSSIBLE_ARTIFACT")
        confidence *= 0.7

    # Score por tabla
    score_amp_mv = score_amp_from_ptp_mv(amp_ptp_mv)

    # Confidence (simple pero útil):
    # - base alta si hay datos
    # - penaliza ventana corta, SNR baja, amplitud extrema
    conf = 90.0

    if duration_sec and duration_sec < 1.0:
        conf -= 15.0
    if snr_ptp < 2.0:
        conf -= 25.0
        flags.append("AMP_LOW_SNR")
    elif snr_ptp < 4.0:
        conf -= 10.0
        flags.append("AMP_MODERATE_SNR")

    if "AMP_POSSIBLE_ASYSTOLE_OR_LEAD_OFF" in flags:
        conf -= 15.0
    if "AMP_VERY_HIGH_POSSIBLE_ARTEFACT" in flags:
        conf -= 10.0

    if not is_valid:
        conf = 0.0

    conf = float(np.clip(conf, 0.0, 100.0))

    # Interpretación breve
    if score_amp_mv <= -3:
        interp = "Amplitud muy baja: posible asistolia/lead-off o contacto muy pobre."
    elif score_amp_mv == -2:
        interp = "Amplitud baja: posible FV/TV atenuada o contacto subóptimo."
    elif score_amp_mv == -1:
        interp = "Amplitud moderada-baja: compatible con FV típica/TV pequeña."
    elif score_amp_mv == 0:
        interp = "Amplitud en rango normal: poco informativa por sí sola."
    else:
        interp = "Amplitud alta: TV monomorfa grande o posible artefacto."

    return {
        "amp_ptp_mv": float(amp_ptp_mv),
        "amp_iqr_mv": float(amp_iqr_mv),
        "amp_rms_mv": float(amp_rms_mv),
        "amp_median_mv": float(amp_median_mv),

        "noise_mad_mv": float(noise_mad_mv),
        "snr_ptp": float(snr_ptp),

        "score_amp_mv": int(score_amp_mv),
        "confidence": float(conf),   # 0–100
        "is_valid": bool(is_valid),
        "flags": flags,
        "n_samples": int(w_clean.size),
        "window_duration_sec": float(duration_sec),

        "percentiles_raw": {"P5": p5, "P25": p25, "P50": p50, "P75": p75, "P95": p95},
        "clinical_interpretation": f"{interp} [conf {conf:.0f}%, SNR~{snr_ptp:.1f}]",
    }