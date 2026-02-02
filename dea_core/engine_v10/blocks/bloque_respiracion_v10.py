# ======================================================================
# ======================================================================
# bloque_respiracion_v10.py
# ======================================================================
# ======================================================================

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bloque_respiracion_v10.py
BLOQUE RESPIRACIÓN V10 – IMPEDANCIA + EDR
----------------------------------------
Filosofía:
  - SOLO VETA (scores negativos) cuando hay respiración eficaz clara.
  - IMPEDANCIA (canal resp) tiene máxima prioridad.
  - EDR (desde ECG) da contexto y puede vetar si es robusto.
  - Si solo hay EDR simple → contexto, NO veto fuerte.

Salida típica:
  {
    "resp_rpm": float,
    "resp_confidence": float 0..100,
    "score_resp_rate": int [-3..0],
    "resp_flags": [...],
    "source": "impedance|pintos_edr|edr_simple|none",
    ...
  }
"""

from __future__ import annotations
from typing import Dict, Any, List, Optional, Tuple
import numpy as np

try:
    from scipy.signal import butter, filtfilt, find_peaks, welch
    HAS_SCIPY_RESP = True
except ImportError:
    HAS_SCIPY_RESP = False

# EDR robusto de PINTOS V10 (opcional)
try:
    from dea_core.engine_v10.core.compute_edr_v10 import compute_edr_v10  # type: ignore
    HAS_PINTOS_EDR = True
except Exception:
    HAS_PINTOS_EDR = False


# -----------------------------
# Utils
# -----------------------------

def _ensure_1d(x: np.ndarray) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    return np.asarray(x, dtype=float).reshape(-1)


def _safe_finite(x: np.ndarray) -> np.ndarray:
    w = _ensure_1d(x)
    return w[np.isfinite(w)]


# -----------------------------
# 1) IMPEDANCIA → RPM
# -----------------------------

def _bandpass_resp(
    signal: np.ndarray,
    fs: int,
    low_hz: float = 0.05,
    high_hz: float = 0.8,
    order: int = 4,
) -> np.ndarray:
    x = _ensure_1d(signal)
    if x.size < fs * 2 or not HAS_SCIPY_RESP:
        return x
    nyq = 0.5 * fs
    low = max(1e-6, low_hz / nyq)
    high = min(0.999, high_hz / nyq)
    if high <= low:
        return x
    try:
        b, a = butter(order, [low, high], btype="band")  # type: ignore
        y = filtfilt(b, a, x)  # type: ignore
    except Exception:
        y = x
    return y


def compute_resp_rpm_impedance(
    resp_window: np.ndarray,
    fs: int = 50,
    max_rpm: float = 48.0,
    min_duration_sec: float = 6.0,
) -> Tuple[float, float, int, List[str], Dict[str, float]]:
    flags: List[str] = []
    w = _safe_finite(resp_window)
    if w.size == 0:
        return 0.0, 0.0, 0, ["RESP_ALL_NON_FINITE"], {}

    duration = w.size / float(fs) if fs and fs > 0 else 0.0
    if duration < min_duration_sec:
        flags.append(f"RESP_WINDOW_SHORT_{duration:.2f}s")
        return 0.0, 0.0, 0, flags, {"window_sec": float(duration)}

    wf = _bandpass_resp(w, fs)
    abs_w = np.abs(wf)

    amp_ptp = float(np.percentile(wf, 95) - np.percentile(wf, 5))
    amp_iqr = float(np.percentile(wf, 75) - np.percentile(wf, 25))

    min_height = float(np.percentile(abs_w, 60))
    distance = int(fs * 0.9)
    if HAS_SCIPY_RESP:
        peaks, _ = find_peaks(abs_w, height=min_height, distance=distance)  # type: ignore
    else:
        peaks = np.array([], dtype=int)

    if peaks.size < 3:
        flags.append("RESP_TOO_FEW_PEAKS")
        return 0.0, 0.0, int(peaks.size), flags, {
            "window_sec": float(duration),
            "amp_ptp": amp_ptp,
            "amp_iqr": amp_iqr,
        }

    periods = np.diff(peaks) / float(fs)
    p_min = 60.0 / max_rpm
    p_max = 20.0  # periodo mínimo 3 RPM
    mask = (periods >= p_min) & (periods <= p_max)
    valid_periods = periods[mask]

    if valid_periods.size < 2:
        flags.append("RESP_NO_VALID_PERIODS")
        return 0.0, 0.0, int(peaks.size), flags, {
            "window_sec": float(duration),
            "amp_ptp": amp_ptp,
            "amp_iqr": amp_iqr,
        }

    median_period = float(np.median(valid_periods))
    rpm = 60.0 / median_period
    rpm = float(np.clip(rpm, 3.0, max_rpm))

    mean_p = float(np.mean(valid_periods))
    std_p = float(np.std(valid_periods)) if valid_periods.size > 1 else 0.0
    cv = std_p / mean_p if mean_p > 0 else 1.0

    base_conf = float(min(1.0, valid_periods.size / 6.0))
    reg_factor = float(np.clip(1.0 - cv, 0.0, 1.0))
    conf = base_conf * reg_factor

    amp_ref = max(amp_iqr, 1e-9)
    amp_ratio = float(np.clip(amp_ptp / (amp_ref + 1e-9), 0.0, 10.0))

    if amp_ptp < 0.02:
        conf *= 0.4
        flags.append("RESP_LOW_AMPLITUDE")
    elif amp_ptp < 0.05:
        conf *= 0.7
        flags.append("RESP_MODERATE_LOW_AMPLITUDE")

    if amp_ratio > 6.0:
        conf *= 0.8
        flags.append("RESP_AMPLITUDE_SHAPE_SUSPICIOUS")

    conf = float(np.clip(conf, 0.0, 1.0))

    if 4.0 <= rpm < 8.0 and conf > 0.5:
        flags.append("POSSIBLE_AGONAL_BREATHING")

    metrics = {
        "window_sec": float(duration),
        "n_peaks": int(peaks.size),
        "n_valid_periods": int(valid_periods.size),
        "cv_period": float(cv),
        "amp_ptp": float(amp_ptp),
        "amp_iqr": float(amp_iqr),
        "amp_ratio": float(amp_ratio),
    }
    return float(rpm), float(conf), int(valid_periods.size), flags, metrics


def score_resp_rate_v10(rpm: float, confidence: float) -> int:
    if not np.isfinite(rpm) or rpm <= 0 or confidence < 0.40:
        return 0

    # Normal 8–30 RPM → veto según confianza
    if 8.0 <= rpm <= 30.0:
        if confidence >= 0.75:
            return -3
        elif confidence >= 0.55:
            return -2
        else:
            return -1

    # Bradipnea / taquipnea moderadas
    if (6.0 <= rpm < 8.0) or (30.0 < rpm <= 48.0):
        return -1

    # <6 RPM → contexto (no veto, puede ser pre-paro)
    return 0


def bloque_respiracion_impedance_v10(
    resp_window: np.ndarray,
    fs_resp: int = 50,
) -> Dict[str, Any]:
    rpm, conf, n_cycles, flags, metrics = compute_resp_rpm_impedance(
        resp_window, fs=fs_resp
    )
    score = score_resp_rate_v10(rpm, conf)

    if rpm == 0.0 or conf < 0.40 or n_cycles < 2:
        main = "NO_RESP_SIGNAL"
    elif rpm < 6.0:
        main = "APNEA_OR_VERY_SLOW"
    elif rpm < 8.0:
        main = "BRADIPNEA"
    elif rpm <= 20.0:
        main = "RESP_NORMAL"
    elif rpm <= 30.0:
        main = "TAQUIPNEA"
    else:
        main = "RESP_HIGH"

    resp_flags = [main]
    for f in flags:
        if f not in resp_flags:
            resp_flags.append(f)

    return {
        "resp_rpm": float(rpm),
        "resp_confidence": float(conf) * 100.0,
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),
        "resp_flags": resp_flags,
        "source": "impedance",
        "details": metrics,
    }


# -----------------------------
# 2) EDR simple desde ECG (fallback)
# -----------------------------

def compute_rpm_edr_simple(ecg_window: np.ndarray, fs_ecg: int = 250) -> float:
    w = _safe_finite(ecg_window)
    if w.size < fs_ecg * 10 or not HAS_SCIPY_RESP:
        return 0.0

    abs_w = np.abs(w)
    min_height = float(np.percentile(abs_w, 75))
    distance = int(fs_ecg * 0.25)
    peaks, props = find_peaks(abs_w, height=min_height, distance=distance)  # type: ignore
    if peaks.size < 4:
        return 0.0

    peak_times = peaks / float(fs_ecg)
    peak_amps = props["peak_heights"]

    fs_resample = 4.0
    t_new = np.arange(peak_times[0], peak_times[-1], 1.0 / fs_resample)
    if t_new.size < 10:
        return 0.0

    from scipy.interpolate import interp1d  # type: ignore

    f_interp = interp1d(peak_times, peak_amps, kind="linear", fill_value="extrapolate")
    edr = f_interp(t_new)
    edr = edr - float(np.mean(edr))

    freqs, power = welch(edr, fs=fs_resample, nperseg=min(len(edr), 256))  # type: ignore
    mask = (freqs >= 0.1) & (freqs <= 0.8)
    if not np.any(mask) or float(np.sum(power[mask])) <= 0:
        return 0.0

    idx = int(np.argmax(power[mask]))
    resp_hz = float(freqs[mask][idx])
    rpm = float(np.clip(resp_hz * 60.0, 3.0, 48.0))
    return float(np.round(rpm, 1))


# -----------------------------
# 3) Análisis de patrones respiratorios
# -----------------------------

def _analyze_respiratory_pattern(
    rpm: float,
    confidence: float,
) -> Dict[str, Any]:
    analysis = {
        "pattern": "UNKNOWN",
        "regularity_score": 0.0,
        "depth_score": 0.0,
        "is_agonal": False,
        "is_cheyne_stokes": False,
        "is_apneustic": False,
    }

    if rpm <= 0 or confidence < 0.4:
        return analysis

    # Respiración agónica clásica (4–8 rpm)
    if 4.0 <= rpm < 8.0 and confidence > 0.5:
        analysis["pattern"] = "AGONAL"
        analysis["is_agonal"] = True
    else:
        # Rango normal / taquipnea
        if 8.0 <= rpm <= 24.0:
            analysis["pattern"] = "NORMAL_OR_MILD"
        elif 24.0 < rpm <= 30.0:
            analysis["pattern"] = "TACHYPNEA"
        elif rpm > 30.0:
            analysis["pattern"] = "VERY_FAST"
        elif rpm < 6.0:
            analysis["pattern"] = "VERY_SLOW"

    analysis["regularity_score"] = float(np.clip(confidence, 0.0, 1.0))
    return analysis


def _score_respiratory_status(
    rpm: float,
    confidence: float,
    pattern_analysis: Dict[str, Any],
) -> Tuple[int, str, List[str]]:
    flags: List[str] = []

    if rpm <= 0 or confidence < 0.4:
        return 0, "NO_VALID_RESP_DATA", ["RESP_NO_DATA"]

    if pattern_analysis.get("is_agonal", False):
        flags.append("RESP_AGONAL_BREATHING")
        if confidence > 0.7:
            return -3, "AGONAL_RESPIRATION", flags
        else:
            return -2, "POSSIBLE_AGONAL_RESPIRATION", flags

    if 8.0 <= rpm <= 24.0:
        if confidence > 0.8:
            flags.append("RESP_NORMAL_HIGH_CONF")
            return -3, "NORMAL_RESPIRATION_HIGH_CONF", flags
        elif confidence > 0.6:
            flags.append("RESP_NORMAL_MODERATE_CONF")
            return -2, "NORMAL_RESPIRATION", flags
        else:
            flags.append("RESP_NORMAL_LOW_CONF")
            return -1, "NORMAL_RESPIRATION_LOW_CONF", flags

    if 24.0 < rpm <= 30.0:
        flags.append("RESP_TACHYPNEA")
        if confidence > 0.7:
            return -2, "TACHYPNEA_HIGH_CONF", flags
        else:
            return -1, "TACHYPNEA", flags

    if 6.0 <= rpm < 8.0:
        flags.append("RESP_BRADYPNEA")
        return -1, "BRADYPNEA", flags

    if rpm > 30.0:
        flags.append("RESP_VERY_RAPID")
        return 0, "VERY_RAPID_RESPIRATION_CONTEXT", flags

    if rpm < 6.0:
        flags.append("RESP_VERY_SLOW")
        return 0, "VERY_SLOW_RESPIRATION_CONTEXT", flags

    return 0, "RESP_CONTEXT_ONLY", flags


# -----------------------------
# 4) EDR robusto PINTOS + orquestador
# -----------------------------

def _compute_pintos_edr_enhanced(ecg_window: np.ndarray, fs: float) -> Dict[str, Any]:
    if not HAS_PINTOS_EDR:
        return {"rpm": 0.0, "confidence": 0.0, "is_valid": False}

    try:
        edr_result = compute_edr_v10(ecg_window, fs)  # type: ignore
        if edr_result.get("is_valid", False):
            return {
                "rpm": edr_result.get("rpm", 0.0),
                "confidence": edr_result.get("edr_confidence", 0.0),
                "is_valid": True,
                "resp_energy": edr_result.get("resp_energy", 0.0),
                "spectral_purity": edr_result.get("spectral_purity", 0.0),
                "spectral_snr": edr_result.get("spectral_snr", 0.0),
                "n_beats_used": edr_result.get("n_beats_used", 0),
                "flags": edr_result.get("flags", []),
            }
    except Exception:
        pass

    return {"rpm": 0.0, "confidence": 0.0, "is_valid": False}


def score_respiracion_v10(
    ecg_window: Optional[np.ndarray],
    fs_ecg: Optional[float],
    score_caos: Optional[float] = None,
    instability: Optional[float] = None,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
    use_pintos_edr: bool = True,
) -> Dict[str, Any]:
    """
    Bloque respiración principal:
      - Si hay canal de impedancia (resp_window + fs_resp) → usa impedancia.
      - Si no, intenta EDR desde ECG.
      - EDR robusto (PINTOS) si está disponible, si no → EDR simple.
      - score_caos / instability se usan solo para rebajar confianza del EDR.
    """

    # 1) Prioridad: canal respiración (impedancia)
    if resp_window is not None and fs_resp is not None and fs_resp > 0:
        imp_res = bloque_respiracion_impedance_v10(resp_window, fs_resp)

        pattern_analysis = _analyze_respiratory_pattern(
            imp_res.get("resp_rpm", 0.0),
            imp_res.get("resp_confidence", 0.0) / 100.0,
        )

        return {
            **imp_res,
            "source": "impedance",
            "pattern_analysis": pattern_analysis,
        }

    # 2) EDR desde ECG
    if ecg_window is not None and fs_ecg is not None and fs_ecg > 0:
        # Si el caos es muy alto, no fiarse de EDR
        if score_caos is not None and score_caos > 1.5:
            return {
                "resp_rpm": 0.0,
                "resp_confidence": 0.0,
                "score_resp_rate": 0,
                "resp_flags": ["EDR_UNRELIABLE_HIGH_CHAOS"],
                "source": "edr_unreliable",
                "interpretation": "EDR unreliable due to high cardiac chaos",
            }

        # 2.a) EDR robusto PINTOS
        if use_pintos_edr and HAS_PINTOS_EDR:
            edr_result = _compute_pintos_edr_enhanced(ecg_window, float(fs_ecg))
            if edr_result.get("is_valid", False):
                rpm = float(edr_result.get("rpm", 0.0))
                conf = float(edr_result.get("confidence", 0.0))

                pattern_analysis = _analyze_respiratory_pattern(rpm, conf)
                score, status, flags = _score_respiratory_status(
                    rpm, conf, pattern_analysis
                )

                interpretation = f"EDR estimate: {rpm:.1f} RPM ({status})"
                if pattern_analysis.get("is_agonal", False):
                    interpretation += " - Agonal breathing suspected"

                recommendations: List[str] = []
                if score <= -2:
                    recommendations.append("Strong evidence of effective respiration")
                elif score == -1:
                    recommendations.append("Moderate evidence of respiration")
                if pattern_analysis.get("is_agonal", False):
                    recommendations.append("Agonal breathing requires immediate attention")

                return {
                    "resp_rpm": float(rpm),
                    "resp_confidence": float(conf * 100.0),
                    "score_resp_rate": int(score),
                    "resp_flags": flags + edr_result.get("flags", []),
                    "pattern_analysis": pattern_analysis,
                    "interpretation": interpretation,
                    "clinical_status": status,
                    "recommendations": recommendations,
                    "source": "pintos_edr",
                    "is_valid": True,
                }

        # 2.b) Fallback EDR simple
        rpm_simple = compute_rpm_edr_simple(ecg_window, int(fs_ecg))
        if rpm_simple > 0.0:
            pattern_analysis = _analyze_respiratory_pattern(rpm_simple, 0.4)
            return {
                "resp_rpm": float(rpm_simple),
                "resp_confidence": 40.0,
                "score_resp_rate": 0,  # NO veto con método simple
                "resp_flags": ["EDR_SIMPLE_METHOD"],
                "pattern_analysis": pattern_analysis,
                "source": "edr_simple",
                "interpretation": f"Simple EDR estimate: {rpm_simple:.1f} RPM (low confidence)",
                "is_valid": True,
            }

    # 3) Sin datos
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESPIRATORY_DATA"],
        "source": "none",
        "interpretation": "No respiratory data available",
        "is_valid": False,
    }


# ----------------------------------------------------------------------
# COMPATIBILIDAD (runner legacy)
# ----------------------------------------------------------------------
# pintos_runner_v10 llama a `bloque_respiracion_v10_1(...)` pasando kwargs
# como ecg_window, fs, resp_window, fs_resp, score_caos, instability, etc.
# En esta versión, el entrypoint correcto para orquestar es score_respiracion_v10.

def bloque_respiracion_v10_1(
    ecg_window=None,
    fs=None,
    score_caos=None,
    instability=None,
    resp_window=None,
    fs_resp=None,
    use_pintos_edr=True,
    **kwargs,
):
    fs_ecg = float(fs) if fs is not None else None
    fs_resp_i = int(fs_resp) if fs_resp is not None else None

    return score_respiracion_v10(
        ecg_window=ecg_window,
        fs_ecg=fs_ecg,
        score_caos=score_caos,
        instability=instability,
        resp_window=resp_window,
        fs_resp=fs_resp_i,
        use_pintos_edr=use_pintos_edr,
    )
