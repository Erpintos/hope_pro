# ============================================================
# BLOQUE ENERGÍA V10.1  (AMPLITUD + SPEC_POWER_4_10)  - COMPLETO
#   - Señal en mV (ya confirmado)
#   - Calcula métricas (amp + spec) y APLICA jerarquía dentro del bloque
#   - Devuelve score_energy listo para sumar en el cerebro
# ============================================================

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.signal import welch


# -----------------------------
# Helpers básicos
# -----------------------------

def _ensure_1d(x: np.ndarray) -> np.ndarray:
    w = np.asarray(x, dtype=float).reshape(-1)
    return w

def _clip01(v: float) -> float:
    return float(max(0.0, min(1.0, v)))

def _bandpower_welch(x: np.ndarray, fs: float, f_lo: float, f_hi: float) -> float:
    """
    Potencia en banda [f_lo, f_hi] (mV^2) usando Welch.
    """
    if x.size < int(fs):  # <1s típico -> poca estabilidad espectral
        return 0.0
    x = x - np.median(x)

    nperseg = int(min(max(256, fs * 2), x.size))  # 2s aprox si se puede
    if nperseg < 64:
        return 0.0

    freqs, psd = welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")
    if freqs.size == 0:
        return 0.0

    m = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(m):
        return 0.0

    return float(np.trapz(psd[m], freqs[m]))

def compute_spec_power_4_10_ratio(
    ecg_window: np.ndarray,
    fs: float,
    total_band: Tuple[float, float] = (0.5, 30.0),
    fv_band: Tuple[float, float] = (4.0, 10.0),
) -> Dict[str, Any]:
    """
    SPEC_POWER robusto y comparable: ratio = P(4-10) / P(0.5-30)
    Devuelve ratio 0..1 + potencias brutas para debug.
    """
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    if w.size < max(64, int(fs * 1.5)):
        return {
            "is_valid": False,
            "flags": ["SPEC_TOO_SHORT"],
            "ratio_4_10": np.nan,
            "band_power_total": 0.0,
            "band_power_4_10": 0.0,
        }

    p_total = _bandpower_welch(w, fs, total_band[0], total_band[1])
    p_fv    = _bandpower_welch(w, fs, fv_band[0], fv_band[1])

    if not np.isfinite(p_total) or p_total <= 1e-12:
        flags.append("SPEC_TOTAL_POWER_TOO_LOW")
        return {
            "is_valid": False,
            "flags": flags,
            "ratio_4_10": np.nan,
            "band_power_total": float(p_total) if np.isfinite(p_total) else 0.0,
            "band_power_4_10": float(p_fv) if np.isfinite(p_fv) else 0.0,
        }

    ratio = float(p_fv / (p_total + 1e-12))
    ratio = float(np.clip(ratio, 0.0, 1.0))

    # sanity flags
    if ratio < 0.02:
        flags.append("SPEC_RATIO_VERY_LOW")
    elif ratio > 0.35:
        flags.append("SPEC_RATIO_VERY_HIGH")

    return {
        "is_valid": True,
        "flags": flags,
        "ratio_4_10": ratio,
        "band_power_total": float(p_total),
        "band_power_4_10": float(p_fv),
    }

def compute_amp_metrics_v10(ecg_window: np.ndarray, fs: Optional[float] = None) -> Dict[str, Any]:
    """
    Amplitud robusta en mV:
      - ptp (P95-P5)
      - iqr (P75-P25)
      - rms (centrado en mediana)
    """
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    if w.size == 0:
        return {
            "is_valid": False,
            "flags": ["AMP_ALL_NON_FINITE"],
            "amp_ptp_mv": 0.0,
            "amp_iqr_mv": 0.0,
            "amp_rms_mv": 0.0,
            "window_duration_sec": 0.0,
        }

    duration_sec = float(w.size / fs) if (fs is not None and fs > 0) else 0.0
    if duration_sec and duration_sec < 0.5:
        flags.append(f"AMP_WINDOW_SHORT_{duration_sec:.2f}s")

    p5, p25, p50, p75, p95 = np.percentile(w, [5, 25, 50, 75, 95])
    amp_ptp = float(max(0.0, p95 - p5))
    amp_iqr = float(max(0.0, p75 - p25))
    x = w - np.median(w)
    amp_rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0

    if amp_ptp < 1e-6:
        flags.append("AMP_NEARLY_FLAT_SIGNAL")

    return {
        "is_valid": True,
        "flags": flags,
        "amp_ptp_mv": amp_ptp,
        "amp_iqr_mv": amp_iqr,
        "amp_rms_mv": amp_rms,
        "window_duration_sec": duration_sec,
        "percentiles": {"p5": float(p5), "p50": float(p50), "p95": float(p95)},
    }


# -----------------------------
# TABLAS (dentro del script, como pediste)
# -----------------------------

def score_amp_ptp_v10(amp_ptp_mv: float) -> Tuple[int, List[str]]:
    """
    Tabla amplitud (mV) -> score_amp
    """
    flags: List[str] = []
    if amp_ptp_mv is None or (not np.isfinite(amp_ptp_mv)) or amp_ptp_mv < 0:
        return 0, ["AMP_INVALID"]

    a = float(amp_ptp_mv)

    # asistolia/lead-off muy probable
    if a < 0.08:
        return -3, ["AMP_VERY_LOW"]
    elif a < 0.15:
        return -2, ["AMP_LOW"]
    elif a < 0.25:
        return -1, ["AMP_MODERATE_LOW"]
    elif a <= 1.50:
        return 0, ["AMP_NORMAL"]
    else:
        # ojo: puede ser TV grande o artefacto
        return +1, ["AMP_HIGH"]

def score_spec_ratio_4_10_v10(ratio_4_10: float, cpr_detected: bool = False) -> Tuple[int, List[str]]:
    """
    Tabla spec_ratio = P(4-10)/P(0.5-30) -> score_spec
    NOTA: ratio es estable entre sistemas; evita umbrales en mV^2 absolutos.
    """
    flags: List[str] = []
    if ratio_4_10 is None or (not np.isfinite(ratio_4_10)) or ratio_4_10 < 0:
        return 0, ["SPEC_INVALID_RATIO"]

    r = float(ratio_4_10)

    # Si hay RCP, el espectro se contamina: volvemos conservadores
    if cpr_detected:
        flags.append("SPEC_CPR_CONTEXT")

    # Umbrales conservadores (ratio):
    #  - FV típica suele concentrar energía relativa en 4-10Hz (ratio más alto)
    if r < 0.05:
        return -2, ["SPEC_FV_RATIO_LOW"] + flags
    elif r < 0.10:
        return -1, ["SPEC_FV_RATIO_BORDERLINE_LOW"] + flags
    elif r < 0.18:
        return 0, ["SPEC_FV_RATIO_NEUTRAL"] + flags
    elif r < 0.28:
        return +1, ["SPEC_FV_RATIO_HIGH"] + flags
    else:
        return +2, ["SPEC_FV_RATIO_VERY_HIGH"] + flags


# -----------------------------
# BLOQUE ENERGÍA (jerarquía dentro del bloque)
# -----------------------------

def bloque_energia_v10_1(
    ecg_window: np.ndarray,
    fs: float,
    df_hz: Optional[float] = None,
    sqi: Optional[float] = None,
    cpr_detected: bool = False,
    weights: Optional[Dict[str, float]] = None,   # {"spec":0.70, "amp":0.30}
) -> Dict[str, Any]:
    """
    BLOQUE_ENERGÍA V10.1 (completo):
      - Calcula amp_ptp_mv (+ rms/iqr por debug)
      - Calcula spec_ratio_4_10 (normalizado)
      - Aplica tablas -> score_amp, score_spec
      - Jerarquía dentro del bloque:
            score_energy = w_spec*score_spec + w_amp*score_amp
        + ajustes/flags (ritmo_peligroso solo se usa fuera, aquí no)

    Devuelve:
      - score_energy (float), confidence (0-100), flags, details
    """
    flags: List[str] = []

    # Pesos por jerarquía (SPEC manda)
    w = weights or {"spec": 0.70, "amp": 0.30}
    w_spec = float(w.get("spec", 0.70))
    w_amp  = float(w.get("amp", 0.30))
    s = w_spec + w_amp
    if s <= 0:
        w_spec, w_amp = 0.70, 0.30
    else:
        w_spec, w_amp = w_spec / s, w_amp / s

    # 1) AMPLITUD (mV)
    amp = compute_amp_metrics_v10(ecg_window, fs=fs)
    amp_ptp = float(amp.get("amp_ptp_mv", 0.0))
    score_amp, amp_flags = score_amp_ptp_v10(amp_ptp)
    flags += list(amp.get("flags", [])) + amp_flags

    # 2) SPEC (ratio normalizado)
    spec = compute_spec_power_4_10_ratio(ecg_window, fs=fs)
    if not spec.get("is_valid", False):
        # Si spec inválido, el bloque se apoya SOLO en amplitud (pero conservador)
        flags += list(spec.get("flags", [])) + ["SPEC_INVALID_FALLBACK_TO_AMP"]
        score_spec = 0
        ratio_4_10 = np.nan
    else:
        ratio_4_10 = float(spec.get("ratio_4_10", np.nan))
        score_spec, spec_flags = score_spec_ratio_4_10_v10(ratio_4_10, cpr_detected=cpr_detected)
        flags += list(spec.get("flags", [])) + spec_flags

    # 3) FUSIÓN jerárquica (dentro del bloque)
    raw_energy = (w_spec * float(score_spec)) + (w_amp * float(score_amp))

    # 4) Ajustes finos (menores, del analista)
    # - LPM implausible no se mira aquí (es ritmo). Aquí solo señal/energía.
    # - Si SQI muy bajo, degradar un poco porque spec puede estar contaminado.
    conf = 90.0
    if sqi is not None and np.isfinite(sqi):
        if sqi < 0.5:
            conf *= 0.6
            flags.append("ENERGY_LOW_SQI_DEGRADED")
        elif sqi < 0.7:
            conf *= 0.8
            flags.append("ENERGY_MEDIUM_SQI_DEGRADED")

    # - Si amplitud extremadamente baja, baja confianza global (posible lead-off/asistolia)
    if amp_ptp < 0.08:
        conf *= 0.75
        flags.append("ENERGY_AMP_VERY_LOW_CONF_DOWN")

    # - Si df_hz “incoherente” con FV (df muy baja) pero spec alto, marcar cautela
    if (df_hz is not None and np.isfinite(df_hz) and spec.get("is_valid", False)
        and np.isfinite(ratio_4_10)):
        if df_hz < 1.0 and ratio_4_10 > 0.25:
            conf *= 0.7
            flags.append("ENERGY_DFHZ_LOW_BUT_SPEC_HIGH_CAUTION")

    conf = float(np.clip(conf, 0.0, 100.0))

    # 5) Clamp score final (conservador y consistente)
    score_energy = float(np.clip(raw_energy, -3.0, 3.0))

    interpretation = (
        f"Energía: score_spec={score_spec}, score_amp={score_amp}, "
        f"w_spec={w_spec:.2f}, w_amp={w_amp:.2f} -> score_energy={score_energy:.2f}, "
        f"conf={conf:.0f}%."
    )

    return {
        "score_energy": score_energy,           # listo para sumar al cerebro
        "confidence": conf,                     # 0-100
        "flags": flags,
        "details": {
            "weights": {"spec": w_spec, "amp": w_amp},
            "amp": {
                "amp_ptp_mv": amp_ptp,
                "amp_iqr_mv": float(amp.get("amp_iqr_mv", 0.0)),
                "amp_rms_mv": float(amp.get("amp_rms_mv", 0.0)),
                "score_amp": int(score_amp),
            },
            "spec": {
                "ratio_4_10": float(ratio_4_10) if np.isfinite(ratio_4_10) else np.nan,
                "band_power_total": float(spec.get("band_power_total", 0.0)),
                "band_power_4_10": float(spec.get("band_power_4_10", 0.0)),
                "score_spec": int(score_spec),
            },
            "context": {
                "df_hz": float(df_hz) if (df_hz is not None and np.isfinite(df_hz)) else np.nan,
                "sqi": float(sqi) if (sqi is not None and np.isfinite(sqi)) else np.nan,
                "cpr_detected": bool(cpr_detected),
            }
        },
        "clinical_interpretation": interpretation,
    }