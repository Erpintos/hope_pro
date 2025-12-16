# ============================================================
# BLOQUE RESPIRACIÓN V10.1 (IMPEDANCIA + EDR fallback)
# - Filosofía: SOLO VETA (scores negativos) cuando hay respiración eficaz clara
# - EDR: SOLO contexto (nunca veta)
# - Mejoras aplicadas:
#   (1) Bandpass 0.05–0.8 Hz (3–48 rpm)
#   (2) Ventana mínima efectiva 6 s para RPM por impedancia
#   (3) Considera amplitud respiratoria para ajustar confianza (sanity check)
#   + Flag agónica (4–8 rpm) como info, no como veto fuerte
# ============================================================

from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from scipy.signal import butter, filtfilt, find_peaks, welch
from scipy.interpolate import interp1d


# -----------------------------
# Utils
# -----------------------------
def _ensure_1d(x: np.ndarray) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    w = np.asarray(x, dtype=float).reshape(-1)
    return w


def _safe_finite(x: np.ndarray) -> np.ndarray:
    w = _ensure_1d(x)
    return w[np.isfinite(w)]


# -----------------------------
# 1) IMPEDANCIA (canal resp)
# -----------------------------
def _bandpass_resp(
    signal: np.ndarray,
    fs: int,
    low_hz: float = 0.05,
    high_hz: float = 0.8,   # (1) subir techo a 0.8 Hz (48 rpm)
    order: int = 4,
) -> np.ndarray:
    """Filtro pasa banda para canal respiratorio (impedancia / banda torácica)."""
    x = _ensure_1d(signal)
    if x.size < fs * 2:
        return x

    nyq = 0.5 * fs
    low = max(1e-6, low_hz / nyq)
    high = min(0.999, high_hz / nyq)
    if high <= low:
        return x

    try:
        b, a = butter(order, [low, high], btype="band")
        y = filtfilt(b, a, x)
    except Exception:
        y = x
    return y


def compute_resp_rpm_impedance(
    resp_window: np.ndarray,
    fs: int = 50,
    max_rpm: float = 48.0,
    min_duration_sec: float = 6.0,  # (2) ventana mínima efectiva
) -> Tuple[float, float, int, List[str], Dict[str, float]]:
    """
    Calcula RPM a partir de canal de respiración (impedancia).
    Devuelve: (rpm, confianza 0–1, nº ciclos válidos, flags, metrics)
    """
    flags: List[str] = []
    w = _safe_finite(resp_window)

    if w.size == 0:
        return 0.0, 0.0, 0, ["RESP_ALL_NON_FINITE"], {}

    duration = w.size / float(fs) if fs and fs > 0 else 0.0
    if duration < min_duration_sec:
        flags.append(f"RESP_WINDOW_SHORT_{duration:.2f}s")
        return 0.0, 0.0, 0, flags, {"window_sec": float(duration)}

    # 1) Filtro respiratorio
    wf = _bandpass_resp(w, fs)

    # 2) Detección de picos (cimas)
    # Usamos señal filtrada (no abs) para preservar amplitud útil,
    # pero picos sobre abs para robustez.
    abs_w = np.abs(wf)
    amp_ptp = float(np.percentile(wf, 95) - np.percentile(wf, 5))
    amp_iqr = float(np.percentile(wf, 75) - np.percentile(wf, 25))

    # Umbral adaptativo
    min_height = float(np.percentile(abs_w, 60))
    # min_dist = 0.9s (≈67 rpm) — suficiente para nuestro max_rpm=48
    distance = int(fs * 0.9)

    peaks, props = find_peaks(abs_w, height=min_height, distance=distance)
    if peaks.size < 3:
        flags.append("RESP_TOO_FEW_PEAKS")
        return 0.0, 0.0, int(peaks.size), flags, {
            "window_sec": float(duration),
            "amp_ptp": amp_ptp,
            "amp_iqr": amp_iqr,
        }

    # 3) Periodos → RPM
    periods = np.diff(peaks) / float(fs)  # s

    # Rango respiratorio útil: 48 rpm -> periodo >= 1.25s
    # Límite inferior fisiológico: 3 rpm -> periodo <= 20s (pero tu ventana suele ser corta)
    p_min = 60.0 / max_rpm           # ~1.25 s
    p_max = 20.0                     # 3 rpm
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

    # 4) Confianza: nº intervalos + regularidad + (3) amplitud sanity
    mean_p = float(np.mean(valid_periods))
    std_p = float(np.std(valid_periods)) if valid_periods.size > 1 else 0.0
    cv = std_p / mean_p if mean_p > 0 else 1.0

    # Base por ciclos (satura en ~6 intervalos)
    base_conf = float(min(1.0, valid_periods.size / 6.0))

    # Regularidad: CV bajo => alto
    reg_factor = float(np.clip(1.0 - cv, 0.0, 1.0))

    conf = base_conf * reg_factor

    # (3) Ajuste suave por amplitud respiratoria (no para vetar más, sino para fiabilidad)
    # Si la señal filtrada es casi plana, reducimos confianza.
    # Nota: el umbral exacto depende del canal de impedancia; lo dejamos conservador.
    # Usa P95-P5 y IQR como referencia.
    amp_ref = max(amp_iqr, 1e-9)
    # ratio robusto de “movimiento útil”: ptp / iqr ~ 1–3 en señales decentes
    amp_ratio = float(np.clip(amp_ptp / (amp_ref + 1e-9), 0.0, 10.0))

    # Penalización por amplitud muy baja
    # si amp_ptp < 0.02 (unidad del canal resp), recortamos bastante
    if amp_ptp < 0.02:
        conf *= 0.4
        flags.append("RESP_LOW_AMPLITUDE")
    elif amp_ptp < 0.05:
        conf *= 0.7
        flags.append("RESP_MODERATE_LOW_AMPLITUDE")

    # Penalización extra si el ratio es raro (indicativo de ruido o picos espurios)
    if amp_ratio > 6.0:
        conf *= 0.8
        flags.append("RESP_AMPLITUDE_SHAPE_SUSPICIOUS")

    conf = float(np.clip(conf, 0.0, 1.0))

    # Flag agónica (informativo)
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
    """
    Score de respiración para el cerebro:
      - Negativo = veto (apoya NO_SHOCK) SOLO si respiración eficaz clara.
      - 0 = no aporta.
    """
    if not np.isfinite(rpm) or rpm <= 0 or confidence < 0.40:
        return 0

    # “prueba de vida” fuerte: 8–30 rpm y buena confianza
    if 8.0 <= rpm <= 30.0:
        if confidence >= 0.75:
            return -3
        elif confidence >= 0.55:
            return -2
        else:
            return -1

    # Rango raro pero con respiración presente → veto flojo
    if (6.0 <= rpm < 8.0) or (30.0 < rpm <= 48.0):
        return -1

    # Muy lento / muy rápido -> no vetamos fuerte
    return 0


def bloque_respiracion_impedance_v10(
    resp_window: np.ndarray,
    fs_resp: int = 50,
) -> Dict[str, Any]:
    rpm, conf, n_cycles, flags, metrics = compute_resp_rpm_impedance(resp_window, fs=fs_resp)
    score = score_resp_rate_v10(rpm, conf)

    # etiqueta principal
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
        "resp_confidence": float(conf) * 100.0,   # 0–100
        "resp_n_cycles": int(n_cycles),
        "score_resp_rate": int(score),            # SOLO negativo o 0
        "resp_flags": resp_flags,
        "source": "impedance",
        "details": metrics,
    }


# -----------------------------
# 2) EDR (desde ECG) — contexto, NUNCA veto
# -----------------------------
def compute_rpm_edr_simple(ecg_window: np.ndarray, fs_ecg: int = 250) -> float:
    """
    EDR simple: amplitud de R, interpolación y Welch.
    SOLO contexto, NO veto.
    """
    w = _safe_finite(ecg_window)
    if w.size < fs_ecg * 10:
        return 0.0

    abs_w = np.abs(w)
    min_height = float(np.percentile(abs_w, 75))
    distance = int(fs_ecg * 0.25)  # 250 ms

    peaks, props = find_peaks(abs_w, height=min_height, distance=distance)
    if peaks.size < 4:
        return 0.0

    peak_times = peaks / float(fs_ecg)
    peak_amps = props["peak_heights"]

    fs_resample = 4.0
    t_new = np.arange(peak_times[0], peak_times[-1], 1.0 / fs_resample)
    if t_new.size < 10:
        return 0.0

    f_interp = interp1d(peak_times, peak_amps, kind="linear", fill_value="extrapolate")
    edr = f_interp(t_new)
    edr = edr - float(np.mean(edr))

    freqs, power = welch(edr, fs=fs_resample, nperseg=min(len(edr), 256))
    mask = (freqs >= 0.1) & (freqs <= 0.8)  # 6–48 rpm
    if not np.any(mask) or float(np.sum(power[mask])) <= 0:
        return 0.0

    idx = int(np.argmax(power[mask]))
    resp_hz = float(freqs[mask][idx])
    rpm = float(np.clip(resp_hz * 60.0, 3.0, 48.0))
    return float(np.round(rpm, 1))


# -----------------------------
# 3) BLOQUE RESPIRACIÓN V10.1 (wrapper para cerebro)
# -----------------------------
def bloque_respiracion_v10_1(
    ecg_window: Optional[np.ndarray],
    fs_ecg: int,
    score_caos: float,
    instability: Optional[float] = None,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Wrapper:
      1) Si hay canal de impedancia -> usa impedancia (veto posible)
      2) Si no hay canal -> usa EDR SOLO si el ritmo no es caótico (score_caos<0 y instability<=4)
      3) Si nada -> devuelve vacío

    NOTA: EDR nunca veta -> score_resp_rate=0 siempre.
    """
    # 1) Canal respiración real
    if resp_window is not None and fs_resp is not None and fs_resp > 0:
        return bloque_respiracion_impedance_v10(resp_window=resp_window, fs_resp=int(fs_resp))

    # 2) Sin canal: EDR solo si “calmo”
    if ecg_window is not None and fs_ecg and fs_ecg > 0:
        if score_caos < 0:
            if instability is not None and float(instability) > 4.0:
                return {
                    "resp_rpm": 0.0,
                    "resp_confidence": 0.0,
                    "resp_n_cycles": 0,
                    "score_resp_rate": 0,
                    "resp_flags": ["EDR_UNRELIABLE_DUE_CHAOS"],
                    "source": "none",
                    "details": {},
                }

            rpm_edr = compute_rpm_edr_simple(ecg_window, fs_ecg)

            # Confianza EDR (solo informativa)
            if 8.0 <= rpm_edr <= 24.0:
                conf = 0.6
            elif 6.0 <= rpm_edr <= 30.0:
                conf = 0.4
            elif rpm_edr > 0:
                conf = 0.1
            else:
                conf = 0.0

            return {
                "resp_rpm": float(rpm_edr),
                "resp_confidence": float(conf) * 100.0,
                "resp_n_cycles": -1,
                "score_resp_rate": 0,  # EDR NUNCA hace veto duro
                "resp_flags": ["EDR_ONLY"] if rpm_edr > 0 else ["EDR_NO_RPM"],
                "source": "edr",
                "details": {"edr_conf": float(conf)},
            }

    # 3) Nada utilizable
    return {
        "resp_rpm": 0.0,
        "resp_confidence": 0.0,
        "resp_n_cycles": 0,
        "score_resp_rate": 0,
        "resp_flags": ["NO_RESP_INFO"],
        "source": "none",
        "details": {},
    }