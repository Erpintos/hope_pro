from __future__ import annotations

import time
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
from scipy.signal import find_peaks, butter, filtfilt, welch

# ============================================================
# LOGGING BÁSICO
# ============================================================

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        "%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# ============================================================
# CONSTANTES GLOBALES
# ============================================================

SHOCK_THRESHOLD = 2.5
REFRACTORY_PERIOD_SEC = 120.0  # 2 minutos


# ============================================================
# HELPERS COMUNES
# ============================================================

def _ensure_array(x: np.ndarray | List[float] | Tuple[float, ...] | None) -> np.ndarray:
    if x is None:
        return np.array([], dtype=float)
    return np.asarray(x, dtype=float)


def _bandpass_filter(
    x: np.ndarray,
    fs: float,
    low: float,
    high: float,
    order: int = 4,
) -> np.ndarray:
    if x.size == 0:
        return x
    try:
        nyq = 0.5 * fs
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, x)
    except Exception as e:
        logger.debug(f"_bandpass_filter fallback: {e}")
        return x


def _highpass_filter(
    x: np.ndarray,
    fs: float,
    cutoff: float,
    order: int = 2,
) -> np.ndarray:
    if x.size == 0:
        return x
    try:
        nyq = 0.5 * fs
        b, a = butter(order, cutoff / nyq, btype="high")
        return filtfilt(b, a, x)
    except Exception as e:
        logger.debug(f"_highpass_filter fallback: {e}")
        return x


def _compute_psd(
    x: np.ndarray,
    fs: float,
    nperseg: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if x.size == 0:
        return np.array([]), np.array([])
    if nperseg is None:
        nperseg = min(len(x), int(fs * 2))
    try:
        f, pxx = welch(x, fs=fs, nperseg=nperseg)
        return f, pxx
    except Exception as e:
        logger.debug(f"_compute_psd fallback: {e}")
        n = len(x)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        pxx = (np.abs(np.fft.rfft(x)) ** 2) / n
        return freqs, pxx


def _safe_find_peaks(
    x: np.ndarray,
    height: Optional[float] = None,
    distance: Optional[int] = None,
) -> np.ndarray:
    if x.size == 0:
        return np.array([], dtype=int)
    try:
        peaks, _ = find_peaks(x, height=height, distance=distance)
        return peaks
    except Exception as e:
        logger.debug(f"_safe_find_peaks error: {e}")
        return np.array([], dtype=int)


# ============================================================
# BLOQUE SQI V10
# ============================================================

def bloque_sqi_v10(ecg_window: np.ndarray, fs: int) -> Dict[str, Any]:
    """
    Índice de calidad de señal:
      - sqi: 0-100
      - usable: True si sqi >= 60 y sin clipping grave
    """
    w = _ensure_array(ecg_window)
    if w.size < fs:
        return {
            "sqi": 0.0,
            "clipping_pct": 0.0,
            "noise_hf_ratio": 0.0,
            "noise_lf_ratio": 0.0,
            "usable": False,
            "flags": ["WINDOW_TOO_SHORT"],
        }

    flags: List[str] = []

    # Quitar offset
    w = w - np.median(w)

    # Clipping
    max_abs = np.max(np.abs(w)) + 1e-9
    clipped = np.sum(np.abs(w) > 0.99 * max_abs)
    clipping_pct = float(clipped) / w.size

    # PSD
    f, pxx = _compute_psd(w, fs)
    if f.size == 0:
        return {
            "sqi": 0.0,
            "clipping_pct": clipping_pct,
            "noise_hf_ratio": 0.0,
            "noise_lf_ratio": 0.0,
            "usable": False,
            "flags": ["PSD_ERROR"],
        }

    total_power = np.trapz(pxx, f) + 1e-12

    lf_mask = (f >= 0.0) & (f < 0.5)     # deriva
    hf_mask = (f >= 40.0) & (f < 100.0)  # ruido muscular

    lf_power = np.trapz(pxx[lf_mask], f[lf_mask]) if np.any(lf_mask) else 0.0
    hf_power = np.trapz(pxx[hf_mask], f[hf_mask]) if np.any(hf_mask) else 0.0

    noise_lf_ratio = float(lf_power / total_power)
    noise_hf_ratio = float(hf_power / total_power)

    sqi = 100.0
    sqi -= 100.0 * min(clipping_pct * 5.0, 1.0)
    sqi -= 50.0 * min(noise_lf_ratio * 2.0, 1.0)
    sqi -= 50.0 * min(noise_hf_ratio * 2.0, 1.0)
    sqi = float(np.clip(sqi, 0.0, 100.0))

    if clipping_pct > 0.05:
        flags.append("CLIPPING")
    if noise_hf_ratio > 0.2:
        flags.append("HIGH_HF_NOISE")
    if noise_lf_ratio > 0.2:
        flags.append("HIGH_LF_DRIFT")

    usable = sqi >= 60.0 and "CLIPPING" not in flags

    return {
        "sqi": sqi,
        "clipping_pct": clipping_pct,
        "noise_hf_ratio": noise_hf_ratio,
        "noise_lf_ratio": noise_lf_ratio,
        "usable": bool(usable),
        "flags": flags,
    }


# ============================================================
# DETECCIÓN DE R-PEAKS
# ============================================================

def detectar_r_peaks(ecg_window: np.ndarray, fs: int) -> np.ndarray:
    """
    Detector de R simple (HP 0.5 Hz + BP 5-20 Hz + envolvente + percentil 85).
    """
    w = _ensure_array(ecg_window)
    if w.size < int(1.5 * fs):
        return np.array([], dtype=int)

    w_hp = _highpass_filter(w, fs, cutoff=0.5)
    w_bp = _bandpass_filter(w_hp, fs, 5.0, 20.0)
    env = np.abs(w_bp)

    thr = np.percentile(env, 85)
    dist = int(0.25 * fs)  # ≥250 ms entre latidos
    peaks = _safe_find_peaks(env, height=thr, distance=dist)

    return peaks


# ============================================================
# BLOQUE VELOCÍMETRO (HR / LPM)
# ============================================================

def bloque_velocimetro(ecg_window: np.ndarray, fs: int) -> Dict[str, Any]:
    """
    HR por RR + pequeño score de ritmo.
    """
    w = _ensure_array(ecg_window)
    peaks = detectar_r_peaks(w, fs)
    if peaks.size < 2:
        return {
            "lpm": 0.0,
            "rr_intervals": [],
            "sdnn": 0.0,
            "confidence": 0.0,
            "score_rate": -3,  # asístole / línea casi plana
        }

    rr = np.diff(peaks) / float(fs)
    rr = rr[rr > 0.25]
    if rr.size == 0:
        return {
            "lpm": 0.0,
            "rr_intervals": [],
            "sdnn": 0.0,
            "confidence": 0.0,
            "score_rate": -3,
        }

    mean_rr = float(np.mean(rr))
    lpm = 60.0 / mean_rr

    sdnn = float(np.std(rr, ddof=1)) if rr.size > 1 else 0.0

    n_beats = rr.size + 1
    conf_count = min(1.0, n_beats / 8.0)
    cv_rr = sdnn / mean_rr if mean_rr > 0 else 1.0
    conf_reg = max(0.0, 1.0 - min(cv_rr, 1.0))
    confidence = 100.0 * (0.6 * conf_count + 0.4 * conf_reg)

    if lpm < 30:
        score_rate = -3
    elif lpm < 40:
        score_rate = -2
    elif lpm < 50:
        score_rate = -1
    elif lpm <= 130:
        score_rate = 0
    elif lpm <= 180:
        score_rate = +1
    else:
        score_rate = +2

    return {
        "lpm": float(lpm),
        "rr_intervals": rr.tolist(),
        "sdnn": sdnn,
        "confidence": float(np.clip(confidence, 0.0, 100.0)),
        "score_rate": int(score_rate),
    }


# ============================================================
# BLOQUE AMPLITUD AMP-PTP-mV
# ============================================================

def bloque_amp_ptp_v10(ecg_window: np.ndarray, fs: int) -> Dict[str, Any]:
    """
    Amplitud pico-pico robusta (1–99 percentil) + score.
    """
    w = _ensure_array(ecg_window)
    if w.size == 0:
        return {"amp_mv": 0.0, "score_amp": 0}

    p_low, p_high = np.percentile(w, [1.0, 99.0])
    amp = float(max(0.0, p_high - p_low))

    # Asistolia / FV fina / señal débil / normal / muy alta
    if amp < 0.05:
        score = -4   # asistolia/plano
    elif amp < 0.15:
        score = -3   # FV muy fina
    elif amp < 0.30:
        score = -2   # señal débil
    elif amp < 0.80:
        score = 0    # rango normal
    else:
        score = +1   # amplitud alta (TV monomórfica fuerte, etc.)

    return {"amp_mv": amp, "score_amp": int(score)}


# ============================================================
# BLOQUE CAOS V10 (instability + PSD + spec-power)
# ============================================================

def bloque_caos_v10_final(
    ecg_window: np.ndarray,
    fs: int,
    rr_intervals: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Caos V10:
      - instability 0–10
      - sdnn (s)
      - lf_hf_ratio (hf/lf 4–10 vs 10–25 Hz)
      - dominant_freq_hz
      - score_caos (-3..+3)
      - sampen (placeholder 0–1 ligado a instability)
    """
    w = _ensure_array(ecg_window)
    if w.size < fs:
        return {
            "instability": 0.0,
            "sdnn": 0.0,
            "lf_hf_ratio": 0.0,
            "dominant_freq_hz": 0.0,
            "score_caos": 0,
            "sampen": 0.0,
        }

    # SDNN a partir de RR
    if rr_intervals is None:
        hr_res = bloque_velocimetro(w, fs)
        rr = np.asarray(hr_res["rr_intervals"], dtype=float)
        sdnn = float(hr_res["sdnn"])
    else:
        rr = np.asarray(rr_intervals, dtype=float)
        sdnn = float(np.std(rr, ddof=1)) if rr.size > 1 else 0.0

    # Banda 4–40 Hz para caos ventricular
    w_hp = _highpass_filter(w, fs, 0.5)
    w_bp = _bandpass_filter(w_hp, fs, 4.0, 40.0)
    f, pxx = _compute_psd(w_bp, fs)
    if f.size == 0:
        return {
            "instability": 0.0,
            "sdnn": sdnn,
            "lf_hf_ratio": 0.0,
            "dominant_freq_hz": 0.0,
            "score_caos": 0,
            "sampen": 0.0,
        }

    # Potencia en 4–10 (LF) y 10–25 (HF)
    lf_mask = (f >= 4.0) & (f <= 10.0)
    hf_mask = (f > 10.0) & (f <= 25.0)

    lf_power = np.trapz(pxx[lf_mask], f[lf_mask]) if np.any(lf_mask) else 0.0
    hf_power = np.trapz(pxx[hf_mask], f[hf_mask]) if np.any(hf_mask) else 0.0

    ratio = float(hf_power / (lf_power + 1e-12))  # spec-power

    # Normalizaciones
    if rr.size > 1:
        sdnn_norm = float(np.clip(sdnn / 0.3, 0.0, 1.5))  # >0.3s muy caótico
    else:
        sdnn_norm = 0.0

    idx_max = int(np.argmax(pxx))
    dominant_freq_hz = float(f[idx_max])
    freq_norm = float(np.clip(dominant_freq_hz / 8.0, 0.0, 1.5))

    ratio_norm = float(np.clip(ratio / 3.0, 0.0, 1.5))

    combined = 0.3 * sdnn_norm + 0.4 * ratio_norm + 0.3 * freq_norm
    instability = float(np.clip(10.0 * combined, 0.0, 10.0))

    if instability < 2.0:
        score_caos = -3
    elif instability < 4.0:
        score_caos = -1
    elif instability < 6.0:
        score_caos = 0
    elif instability < 8.0:
        score_caos = +2
    else:
        score_caos = +3

    # Aquí va tu SampEn real si quieres; por ahora placeholder consistente
    sampen = float(instability / 10.0)

    return {
        "instability": instability,
        "sdnn": sdnn,
        "lf_hf_ratio": ratio,
        "dominant_freq_hz": dominant_freq_hz,
        "score_caos": int(score_caos),
        "sampen": sampen,
    }


# ============================================================
# BLOQUE RESPIRACIÓN (IMPEDANCIA + EDR)
# ============================================================

def compute_resp_rpm(resp_window: np.ndarray, fs_resp: int) -> Tuple[float, float, int, str, List[str]]:
    """
    Frecuencia respiratoria por impedancia.
    """
    w = _ensure_array(resp_window)
    if w.size < fs_resp * 2:
        return 0.0, 0.0, 0, "NO_RESP", ["RESP_WINDOW_TOO_SHORT"]

    w_f = _bandpass_filter(w, fs_resp, 0.05, 0.7)

    env = np.abs(w_f - np.median(w_f))
    thr = np.percentile(env, 70)
    dist = int(fs_resp * 1.0)  # ≥1s entre respiros
    peaks = _safe_find_peaks(env, height=thr, distance=dist)
    n_peaks = int(peaks.size)

    dur_s = w.size / float(fs_resp)
    rpm = 0.0
    if dur_s > 0 and n_peaks > 1:
        rpm = 60.0 * n_peaks / dur_s

    # confianza
    if n_peaks >= 6:
        conf = 1.0
    elif n_peaks >= 3:
        conf = 0.6
    elif n_peaks >= 1:
        conf = 0.3
    else:
        conf = 0.0

    pattern = "NO_RESP"
    flags: List[str] = []

    if rpm == 0.0 or n_peaks == 0:
        pattern = "APNEA_OR_NO_BREATH"
    elif 8.0 <= rpm <= 24.0:
        pattern = "NORMAL_BREATHING"
    elif rpm > 24.0:
        pattern = "TACHYPNEA"
    elif 4.0 <= rpm < 8.0:
        pattern = "POSSIBLE_AGONAL_BREATHING"
    else:
        pattern = "SEVERE_BRADYPNEA"

    if pattern == "POSSIBLE_AGONAL_BREATHING":
        flags.append("POSSIBLE_AGONAL_BREATHING")

    return float(rpm), float(conf), n_peaks, pattern, flags


def compute_rpm_edr(ecg_window: np.ndarray, fs: int) -> Tuple[float, float]:
    """
    EDR simple: amplitud QRS suavizada + recuento de oscilaciones.
    """
    w = _ensure_array(ecg_window)
    if w.size < int(3 * fs):
        return 0.0, 0.0

    peaks = detectar_r_peaks(w, fs)
    if peaks.size < 4:
        return 0.0, 0.0

    qrs_amp = np.abs(w[peaks] - np.median(w))
    if qrs_amp.size < 3:
        return 0.0, 0.0

    window = max(3, int(0.5 * (fs / max(1, len(peaks) / (len(w) / fs)))))
    kernel = np.ones(window) / window
    edr_signal = np.convolve(qrs_amp, kernel, mode="same")

    edr_thr = np.percentile(edr_signal, 60)
    edr_peaks = _safe_find_peaks(edr_signal, height=edr_thr, distance=1)
    n_osc = int(edr_peaks.size)
    dur_s = len(w) / float(fs)
    rpm = 0.0
    if dur_s > 0 and n_osc > 1:
        rpm = 60.0 * n_osc / dur_s

    rr = np.diff(peaks) / float(fs)
    if rr.size >= 4 and np.mean(rr) > 0:
        cv = float(np.std(rr, ddof=1) / np.mean(rr))
        rr_conf = max(0.0, 1.0 - min(cv, 1.0))
    else:
        rr_conf = 0.3

    return float(rpm), float(rr_conf)


def bloque_respiracion_v10_final(
    resp_window: Optional[np.ndarray],
    fs_resp: Optional[int],
    ecg_window: Optional[np.ndarray],
    fs_ecg: Optional[int],
    score_caos: float,
    instability: float,
    apnea_start_time: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Prioridad:
      1) Impedancia (veto duro)
      2) EDR solo si no hay caos extremo
    """
    # 1) IMPEDANCIA
    if resp_window is not None and fs_resp is not None:
        rpm, conf, n_peaks, pattern, flags = compute_resp_rpm(resp_window, fs_resp)

        # Detección de apnea prolongada
        if pattern == "APNEA_OR_NO_BREATH" and apnea_start_time is not None:
            apnea_duration = time.time() - apnea_start_time
            if apnea_duration > 20.0:  # 20 segundos
                pattern = "PROLONGED_APNEA"
                flags.append("PROLONGED_APNEA")

        if pattern == "NORMAL_BREATHING":
            score_resp = -3  # veto fuerte a shock
        elif pattern == "TACHYPNEA":
            score_resp = -1
        elif pattern == "SEVERE_BRADYPNEA":
            score_resp = 0
        elif pattern == "POSSIBLE_AGONAL_BREATHING":
            score_resp = 0  # contexto de pre-paro
        elif pattern == "PROLONGED_APNEA":
            score_resp = +4  # apnea prolongada > 20s
        elif pattern == "APNEA_OR_NO_BREATH":
            score_resp = +3  # paro respiratorio
        else:
            score_resp = 0

        return {
            "source": "impedance",
            "resp_rpm": rpm,
            "resp_confidence": conf,
            "resp_n_peaks": n_peaks,
            "resp_pattern": pattern,
            "score_resp_rate": int(score_resp),
            "resp_flags": flags + ["HARDWARE_DATA"],
        }

    # 2) SIN IMPEDANCIA → EDR
    if ecg_window is None or fs_ecg is None or _ensure_array(ecg_window).size == 0:
        return {
            "source": "none",
            "resp_rpm": 0.0,
            "resp_confidence": 0.0,
            "resp_n_peaks": 0,
            "resp_pattern": "NO_RESP",
            "score_resp_rate": 0,
            "resp_flags": ["NO_DATA"],
        }

    # Si hay mucho caos, no fiarse de EDR
    if instability > 4.0 or score_caos >= 2:
        return {
            "source": "none",
            "resp_rpm": 0.0,
            "resp_confidence": 0.0,
            "resp_n_peaks": 0,
            "resp_pattern": "CHAOS_VETO",
            "score_resp_rate": 0,
            "resp_flags": ["EDR_DISABLED_BY_CHAOS"],
        }

    rpm_edr, conf_rr = compute_rpm_edr(ecg_window, fs_ecg)

    if 8.0 <= rpm_edr <= 30.0:
        pattern = "NORMAL_BREATHING_ESTIMATED"
        score_resp = -2   # veto suave
        resp_conf = min(1.0, conf_rr * 0.8)
        flags = ["EDR_PHYSIOLOGICAL"]
    else:
        pattern = "INDETERMINATE"
        score_resp = 0
        resp_conf = min(0.3, conf_rr)
        flags = ["EDR_OUT_OF_BOUNDS"]

    return {
        "source": "edr",
        "resp_rpm": float(rpm_edr),
        "resp_confidence": float(resp_conf),
        "resp_n_peaks": 0,
        "resp_pattern": pattern,
        "score_resp_rate": int(score_resp),
        "resp_flags": flags,
    }


# ============================================================
# BLOQUE QRS_WIDTH V10
# ============================================================

def _qrs_templates_from_peaks(
    ecg_window: np.ndarray,
    fs: int,
    peaks: np.ndarray,
    win_ms: float = 150.0,
) -> np.ndarray:
    """Ventanas centradas en R para análisis de morfología."""
    w = _ensure_array(ecg_window)
    if w.size == 0 or peaks.size == 0:
        return np.empty((0, 0), dtype=float)

    half_win = int(win_ms * 1e-3 * fs)
    snippets = []
    for p in peaks:
        start = p - half_win
        end = p + half_win
        if start < 0 or end >= len(w):
            continue
        seg = w[start:end].copy()
        seg -= np.median(seg)
        snippets.append(seg)

    if not snippets:
        return np.empty((0, 0), dtype=float)

    return np.stack(snippets, axis=0)


def bloque_qrs_width_v10(
    ecg_window: np.ndarray,
    fs: int,
    hr_bpm: Optional[float] = None,
) -> Dict[str, Any]:
    """
    QRS_WIDTH + score TV/SVT.
    """
    w = _ensure_array(ecg_window)
    if w.size < int(3 * fs):
        return {
            "qrs_width_ms": 0.0,
            "classification": "UNCERTAIN",
            "confidence": 0.0,
            "score_width": 0,
            "score_rationale": "Ventana ECG demasiado corta",
        }

    peaks = detectar_r_peaks(w, fs)
    if peaks.size < 4:
        return {
            "qrs_width_ms": 0.0,
            "classification": "UNCERTAIN",
            "confidence": 0.0,
            "score_width": 0,
            "score_rationale": "Pocos QRS detectados",
        }

    snippets = _qrs_templates_from_peaks(w, fs, peaks, win_ms=150.0)
    if snippets.size == 0:
        return {
            "qrs_width_ms": 0.0,
            "classification": "UNCERTAIN",
            "confidence": 0.0,
            "score_width": 0,
            "score_rationale": "No se pudieron extraer latidos",
        }

    template = np.median(snippets, axis=0)
    template_abs = np.abs(template - np.median(template))

    max_h = float(np.max(template_abs) + 1e-9)
    threshold = 0.15 * max_h

    center_idx = len(template_abs) // 2

    onset = center_idx
    for i in range(center_idx, 0, -1):
        if template_abs[i] < threshold:
            onset = i
            break
    offset = center_idx
    for i in range(center_idx, len(template_abs)):
        if template_abs[i] < threshold:
            offset = i
            break

    width_samples = max(1, offset - onset)
    width_ms = float(width_samples / fs * 1000.0)
    width_ms = float(np.clip(width_ms, 40.0, 200.0))

    # variabilidad beat-to-beat
    widths = []
    for seg in snippets:
        seg_abs = np.abs(seg - np.median(seg))
        th = 0.15 * (np.max(seg_abs) + 1e-9)
        c = len(seg_abs) // 2
        on, off = c, c
        for i in range(c, 0, -1):
            if seg_abs[i] < th:
                on = i
                break
        for i in range(c, len(seg_abs)):
            if seg_abs[i] < th:
                off = i
                break
        w_s = max(1, off - on)
        widths.append(w_s / fs * 1000.0)
    widths = np.asarray(widths, dtype=float)
    if widths.size < 2:
        cv_width = 1.0
    else:
        cv_width = float(np.std(widths, ddof=1) / (np.mean(widths) + 1e-9))

    n_complexes = int(widths.size)
    conf_n = min(1.0, n_complexes / 8.0)
    conf_var = max(0.0, 1.0 - min(cv_width, 1.0))
    confidence = float(np.clip(100.0 * (0.6 * conf_n + 0.4 * conf_var), 0.0, 100.0))

    # Clasificación por ancho
    if width_ms < 100.0:
        classification = "NARROW_STRONG"
        base_score = -2
        rationale = f"QRS muy estrecho ({width_ms:.0f} ms) – origen supraventricular muy probable"
    elif width_ms < 120.0:
        classification = "NARROW"
        base_score = -1
        rationale = f"QRS estrecho ({width_ms:.0f} ms) – origen supraventricular probable"
    elif width_ms < 140.0:
        classification = "BORDERLINE"
        base_score = 0
        rationale = f"QRS en zona gris ({width_ms:.0f} ms) – compatible con TV lenta o bloqueo de rama"
    elif width_ms < 160.0:
        classification = "WIDE"
        base_score = +1
        rationale = f"QRS ancho ({width_ms:.0f} ms) – sospecha de origen ventricular"
    else:
        classification = "VERY_WIDE"
        base_score = +2
        rationale = f"QRS muy ancho ({width_ms:.0f} ms) – típico de TV monomórfica"

    # Boost por FC alta
    if hr_bpm is not None and hr_bpm > 150 and base_score > 0:
        base_score = min(base_score + 1, +3)
        rationale += " | FC muy alta → refuerza sospecha ventricular"

    # Ajuste por confianza
    if confidence < 40.0:
        score_width = 0
        rationale += " | Confianza baja, neutralizado"
    elif confidence < 70.0:
        score_width = int(round(base_score * 0.5))
        rationale += " | Confianza moderada, impacto reducido"
    else:
        score_width = base_score
        rationale += " | Alta confianza"

    return {
        "qrs_width_ms": width_ms,
        "classification": classification,
        "confidence": confidence,
        "score_width": int(score_width),
        "score_rationale": rationale,
    }


# ============================================================
# BLOQUE AXIS V10 (MORFOLOGÍA POLIMÓRFICA / ALTERNANS)
# ============================================================

def bloque_axis_v10(
    ecg_window: np.ndarray,
    fs: int,
    peaks: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    w = _ensure_array(ecg_window)
    if w.size < int(3 * fs):
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability": 0.0,
            "axis_score": 0,
        }

    if peaks is None:
        peaks = detectar_r_peaks(w, fs)
    if peaks.size < 5:
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability": 0.0,
            "axis_score": 0,
        }

    snippets = _qrs_templates_from_peaks(w, fs, peaks, win_ms=150.0)
    if snippets.shape[0] < 5:
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability": 0.0,
            "axis_score": 0,
        }

    norm_snips = []
    amps = []
    for seg in snippets:
        seg = seg - np.mean(seg)
        amp = np.max(np.abs(seg)) + 1e-9
        amps.append(amp)
        norm_snips.append(seg / amp)
    norm_snips = np.stack(norm_snips, axis=0)
    amps = np.asarray(amps, dtype=float)

    corrs = []
    for i in range(len(norm_snips) - 1):
        a = norm_snips[i]
        b = norm_snips[i + 1]
        num = float(np.dot(a, b))
        den = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        corrs.append(num / den)
    corrs = np.asarray(corrs, dtype=float)

    if corrs.size == 0:
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability": 0.0,
            "axis_score": 0,
        }

    mean_corr = float(np.mean(corrs))
    axis_stability = float(np.clip(mean_corr, -1.0, 1.0))

    if amps.size > 1:
        cv_amp = float(np.std(amps, ddof=1) / (np.mean(amps) + 1e-9))
    else:
        cv_amp = 0.0

    pattern = "UNDETERMINED"
    axis_score = 0

    if axis_stability > 0.9 and cv_amp < 0.1:
        pattern = "STABLE"
        axis_score = -1
    else:
        if amps.size >= 6:
            a_norm = (amps - np.mean(amps)) / (np.std(amps) + 1e-9)
            alt_pattern = np.array([1 if i % 2 == 0 else -1 for i in range(len(a_norm))])
            corr_alt = float(np.corrcoef(a_norm, alt_pattern)[0, 1])
            if abs(corr_alt) > 0.6:
                pattern = "ALTERNANS"
                axis_score = +1
            else:
                if axis_stability < 0.6 and cv_amp > 0.3:
                    pattern = "POLYMORPHIC"
                    axis_score = +2
                else:
                    pattern = "VARIABLE"
                    axis_score = 0
        else:
            if axis_stability < 0.6 and cv_amp > 0.3:
                pattern = "POLYMORPHIC"
                axis_score = +2
            else:
                pattern = "VARIABLE"
                axis_score = 0

    return {
        "axis_pattern": pattern,
        "axis_stability": axis_stability,
        "axis_score": int(axis_score),
    }


# ============================================================
# DETECCIÓN PRE-PARO (BRADICARDIA + RESPIRACIÓN AGÓNICA)
# ============================================================

def detect_pre_arrest_scenario(
    bpm: float,
    resp_pattern: str,
    score_caos: int,
    instability: float,
) -> Dict[str, Any]:
    is_brady = bpm < 50.0
    is_resp_failure = resp_pattern in [
        "POSSIBLE_AGONAL_BREATHING",
        "SEVERE_BRADYPNEA",
        "APNEA_OR_NO_BREATH",
        "PROLONGED_APNEA",
    ]
    is_not_vf = score_caos < 3 and instability < 8.0

    if is_brady and is_resp_failure and is_not_vf:
        return {
            "detected": True,
            "mode": "RESPIRATORY_ALERT",
            "reason": "Bradicardia + respiración agónica/apnea sin VF clara – iniciar RCP inmediata",
            "ui_action": "FORCE_CPR_PROMPT",
        }

    return {
        "detected": False,
        "mode": "STANDARD",
        "reason": "",
        "ui_action": "NONE",
    }


# ============================================================
# VETO QRS ESTRECHO
# ============================================================

def aplicar_veto_qrs_estrecho(
    score_global: float,
    qrs_score: int,
    qrs_conf: float,
    instability: float,
) -> float:
    """
    QRS estrecho (score ≤ -1) + buena confianza + sin caos extremo → limitar score global.
    """
    if (qrs_score <= -1) and (qrs_conf > 60.0) and (instability < 7.0):
        score_global = max(-1.0, score_global)
        logger.info("VETO QRS: estrecho y confiable → probable SVT, limitando score_global")
    return score_global


# ============================================================
# CONFIANZA GLOBAL V3 (MEJORADA)
# ============================================================

def compute_global_confidence_v3(components: Dict[str, Any]) -> float:
    """
    Confianza global mejorada con protección para NaN/edge cases.
    """
    conf_values = []
    
    # 1) SQI confidence
    sqi = components.get("sqi", {})
    if sqi.get("usable", False):
        conf_values.append(1.0)
        logger.debug("Confianza SQI: ALTA (usable=True)")
    else:
        conf_values.append(0.2)
        logger.debug("Confianza SQI: BAJA (usable=False)")
    
    # 2) HR confidence
    hr = components.get("hr", {})
    n_rr = len(hr.get("rr_intervals", []))
    hr_conf_raw = hr.get("confidence", 0.0)
    
    # Validar que la confianza está en rango 0-100
    if not np.isfinite(hr_conf_raw):
        hr_conf_raw = 0.0
    
    hr_conf = max(0.0, min(100.0, hr_conf_raw)) / 100.0
    conf_hr_count = min(1.0, n_rr / 8.0)
    hr_combined = conf_hr_count * hr_conf
    conf_values.append(hr_combined)
    logger.debug(f"Confianza HR: count={conf_hr_count:.2f}, raw={hr_conf:.2f}, combined={hr_combined:.2f}")
    
    # 3) Caos consistency
    caos = components.get("caos", {})
    inst = caos.get("instability", 0.0)
    samp = caos.get("sampen", 0.0)
    
    if np.isfinite(inst) and np.isfinite(samp):
        # Alta confianza si métricas son consistentes entre sí
        if (inst > 4.0 and samp > 1.0) or (inst < 3.0 and samp < 0.8):
            caos_conf = 0.8
            logger.debug(f"Confianza CAOS: ALTA (inst={inst:.1f}, samp={samp:.2f} consistentes)")
        else:
            caos_conf = 0.4
            logger.debug(f"Confianza CAOS: MEDIA (inst={inst:.1f}, samp={samp:.2f} no totalmente consistentes)")
    else:
        caos_conf = 0.3
        logger.debug("Confianza CAOS: BAJA (valores no finitos)")
    
    conf_values.append(caos_conf)
    
    # 4) QRS confidence
    qrs = components.get("qrs_width", {})
    qrs_conf_raw = qrs.get("confidence", 0.0)
    
    if not np.isfinite(qrs_conf_raw):
        qrs_conf_raw = 0.0
    
    qrs_conf = max(0.0, min(100.0, qrs_conf_raw)) / 100.0
    conf_values.append(qrs_conf)
    logger.debug(f"Confianza QRS: {qrs_conf:.2f}")
    
    # 5) Resp confidence (si disponible y confiable)
    resp = components.get("resp", {})
    resp_source = resp.get("source", "none")
    
    if resp_source == "impedance":
        resp_conf_raw = resp.get("resp_confidence", 0.0)
        if np.isfinite(resp_conf_raw):
            resp_conf = max(0.0, min(1.0, resp_conf_raw))
            conf_values.append(resp_conf)
            logger.debug(f"Confianza RESP (impedance): {resp_conf:.2f}")
    
    # Calcular media, ignorando NaN si los hubiera
    valid_confs = [c for c in conf_values if np.isfinite(c)]
    
    if not valid_confs:
        return 0.0
    
    global_conf = float(np.mean(valid_confs))
    global_conf = float(np.clip(global_conf, 0.0, 1.0))
    
    logger.debug(f"Confianza global final: {global_conf:.3f} (basada en {len(valid_confs)} métricas)")
    return global_conf


# ============================================================
# CHECK DE CONSISTENCIA ENTRE BLOQUES
# ============================================================

def check_consistency_patterns(components: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verifica consistencia entre métricas clave para identificar patrones clínicos.
    """
    hr = components.get("hr", {})
    caos = components.get("caos", {})
    qrs_width = components.get("qrs_width", {})
    axis = components.get("axis", {})
    resp = components.get("resp", {})
    amp = components.get("amp", {})
    
    bpm = hr.get("lpm", 0.0)
    instability = caos.get("instability", 0.0)
    qrs_ms = qrs_width.get("qrs_width_ms", 0.0)
    axis_pattern = axis.get("axis_pattern", "")
    resp_pattern = resp.get("resp_pattern", "")
    amp_score = amp.get("score_amp", 0)
    
    patterns = []
    rationales = []
    
    # 1) TV MONOMÓRFICA TÍPICA
    # FC alta + QRS ancho + baja inestabilidad + morfología estable
    if (bpm > 150 and qrs_ms > 140 and instability < 4.0 and 
        axis_pattern in ["STABLE", "VARIABLE"]):
        patterns.append("CONSISTENT_WITH_MONOMORPHIC_VT")
        rationales.append(
            f"TV monomórfica sugerida: FC={bpm:.0f}, QRS={qrs_ms:.0f}ms, "
            f"instability={instability:.1f}, axis={axis_pattern}"
        )
    
    # 2) FIBRILACIÓN VENTRICULAR
    # FC muy alta + inestabilidad alta + QRS no medible/irregular
    if (bpm > 200 and instability > 7.0):
        patterns.append("CONSISTENT_WITH_VF")
        rationales.append(
            f"FV sugerida: FC={bpm:.0f}, instability={instability:.1f} (alta)"
        )
    
    # 3) TAQUICARDIA SUPRAVENTRICULAR
    # FC alta + QRS estrecho + respiración presente
    if (bpm > 150 and qrs_ms < 120 and 
        resp_pattern not in ["APNEA_OR_NO_BREATH", "PROLONGED_APNEA"]):
        patterns.append("CONSISTENT_WITH_SVT")
        rationales.append(
            f"SVT sugerida: FC={bpm:.0f}, QRS={qrs_ms:.0f}ms (estrecho), "
            f"resp={resp_pattern}"
        )
    
    # 4) ASISTOLIA / ACTIVIDAD ELÉCTRICA SIN PULSO
    # Bradicardia extrema + apnea + amplitud muy baja
    if (bpm < 40 and 
        resp_pattern in ["APNEA_OR_NO_BREATH", "PROLONGED_APNEA"] and
        amp_score <= -3):
        patterns.append("CONSISTENT_WITH_ASYSTOLE_PEA")
        rationales.append(
            f"Asistolia/PEA sugerida: FC={bpm:.0f}, apnea={resp_pattern}, "
            f"amp score={amp_score}"
        )
    
    # 5) RITMO SINUSAL / ESTABLE
    # FC normal + QRS estrecho + respiración normal + baja inestabilidad
    if (60 <= bpm <= 100 and qrs_ms < 120 and 
        resp_pattern == "NORMAL_BREATHING" and instability < 3.0):
        patterns.append("CONSISTENT_WITH_SINUS_RHYTHM")
        rationales.append(
            f"Ritmo sinusal sugerido: FC={bpm:.0f}, QRS={qrs_ms:.0f}ms, "
            f"resp normal, instability baja"
        )
    
    # 6) TORSADES DE POINTES / TV POLIMÓRFICA
    # FC alta + inestabilidad media-alta + patrón polimórfico
    if (bpm > 150 and 5.0 < instability < 8.0 and 
        axis_pattern == "POLYMORPHIC"):
        patterns.append("CONSISTENT_WITH_POLYMORPHIC_VT")
        rationales.append(
            f"TV polimórfica/Torsades sugerida: FC={bpm:.0f}, "
            f"instability={instability:.1f}, axis={axis_pattern}"
        )
    
    consistency_score = len(patterns)  # Más patrones consistentes = mayor score
    
    return {
        "detected_patterns": patterns,
        "rationales": rationales,
        "consistency_score": consistency_score,
        "summary": f"{len(patterns)} patron(es) consistente(s) detectado(s)"
    }


# ============================================================
# CEREBRO V10 FINAL – CON TODAS LAS MEJORAS INTEGRADAS
# ============================================================

def brain_rules_v10_final(
    ecg_window: np.ndarray,
    fs_ecg: int,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
    time_since_last_shock: float = 999.0,
    apnea_start_time: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Versión FINAL con todas las mejoras integradas.
    
    Args:
        ecg_window: Señal ECG en mV
        fs_ecg: Frecuencia de muestreo ECG (Hz)
        resp_window: Señal de respiración/impedancia (opcional)
        fs_resp: Frecuencia de muestreo respiración (Hz)
        time_since_last_shock: Segundos desde último shock (default: grande)
        apnea_start_time: Timestamp de inicio de apnea (opcional)
    
    Returns:
        Dict completo con todas las secciones nuevas y originales
    """
    ecg = _ensure_array(ecg_window)
    
    # ========== 1) EJECUCIÓN DE BLOQUES ==========
    sqi_res = bloque_sqi_v10(ecg, fs_ecg)
    hr_res = bloque_velocimetro(ecg, fs_ecg)
    bpm = hr_res["lpm"]
    rr_intervals = hr_res["rr_intervals"]
    
    amp_res = bloque_amp_ptp_v10(ecg, fs_ecg)
    
    caos_res = bloque_caos_v10_final(ecg, fs_ecg, rr_intervals=rr_intervals)
    instability = caos_res["instability"]
    score_caos = caos_res["score_caos"]
    
    resp_res = bloque_respiracion_v10_final(
        resp_window=resp_window,
        fs_resp=fs_resp,
        ecg_window=ecg,
        fs_ecg=fs_ecg,
        score_caos=score_caos,
        instability=instability,
        apnea_start_time=apnea_start_time,
    )
    
    qrs_res = bloque_qrs_width_v10(ecg, fs_ecg, hr_bpm=bpm)
    
    peaks = detectar_r_peaks(ecg, fs_ecg)
    axis_res = bloque_axis_v10(ecg, fs_ecg, peaks=peaks)
    
    # ========== 2) DETECCIONES ESPECIALES ==========
    pre_arrest = detect_pre_arrest_scenario(
        bpm=bpm,
        resp_pattern=resp_res.get("resp_pattern", "NO_RESP"),
        score_caos=score_caos,
        instability=instability,
    )
    
    # ✅ 1. ASISTOLIA como decisión explícita (AJUSTE 1)
    is_asystole = (amp_res["score_amp"] <= -3) and (bpm < 40)
    
    # ========== 3) ANÁLISIS DE CONSISTENCIA ==========
    components_for_consistency = {
        "hr": hr_res,
        "caos": caos_res,
        "qrs_width": qrs_res,
        "axis": axis_res,
        "resp": resp_res,
        "amp": amp_res,
    }
    
    # ✅ 4. CHECK DE CONSISTENCIA (AJUSTE 4)
    consistency = check_consistency_patterns(components_for_consistency)
    
    # ========== 4) SCORES Y PESOS ==========
    scores = {
        "amp": amp_res.get("score_amp", 0),
        "rate": hr_res.get("score_rate", 0),
        "caos": score_caos,
        "resp": resp_res.get("score_resp_rate", 0),
        "qrs_width": qrs_res.get("score_width", 0),
        "axis": axis_res.get("axis_score", 0),
    }
    
    weights = {
        "amp": 0.15,
        "rate": 0.10,
        "caos": 0.25,
        "resp": 0.20,
        "qrs_width": 0.20,
        "axis": 0.10,
    }
    
    base_score = 0.0
    for k in scores:
        base_score += scores[k] * weights[k]
    
    # Veto QRS estrecho
    base_score = aplicar_veto_qrs_estrecho(
        base_score,
        qrs_score=qrs_res.get("score_width", 0),
        qrs_conf=qrs_res.get("confidence", 0.0),
        instability=instability,
    )
    
    # ========== 5) CONFIANZA GLOBAL ==========
    components_for_confidence = {
        "sqi": sqi_res,
        "hr": hr_res,
        "caos": caos_res,
        "qrs_width": qrs_res,
        "resp": resp_res,
    }
    
    # ✅ 2. CONFIANZA GLOBAL V3 (AJUSTE 2)
    global_conf = compute_global_confidence_v3(components_for_confidence)
    
    # ========== 6) DECISIÓN FINAL (PRIORIDADES) ==========
    final_decision = "NO_SHOCK_MONITOR"
    reason = "Ritmo probablemente no shockable, monitorizar"
    refractory_override = False
    
    # PRIORIDAD 1 – PRE-PARO (máxima prioridad)
    if pre_arrest["detected"]:
        final_decision = "CPR_ALERT"
        reason = "Bradicardia + respiración agónica/apnea sin VF clara – iniciar RCP inmediata"
    
    # PRIORIDAD 2 – ASISTOLIA / LÍNEA PLANA (✅ AJUSTE 1 IMPLEMENTADO)
    elif is_asystole:
        final_decision = "NO_SHOCK_ASYS"
        reason = "Asistolia confirmada (amplitud <0.15 mV + FC <40) – NO shock, iniciar RCP inmediata"
    
    # ✅ 3. PERIODO REFRACTARIO (AJUSTE 3)
    elif (time_since_last_shock < REFRACTORY_PERIOD_SEC and 
          base_score >= SHOCK_THRESHOLD):
        final_decision = "NO_SHOCK_REFRACTORY"
        reason = f"Periodo refractario activo ({time_since_last_shock:.0f}s < {REFRACTORY_PERIOD_SEC}s)"
        refractory_override = True
    
    # PRIORIDAD 4 – SHOCK ADVISED
    elif base_score >= SHOCK_THRESHOLD:
        final_decision = "SHOCK_ADVISED"
        reason = "Alta probabilidad de ritmo ventricular shockable"
    
    # PRIORIDAD 5 – NO SHOCK CLARO
    elif base_score <= -1.5:
        final_decision = "NO_SHOCK"
        reason = "Baja probabilidad de ritmo shockable"
    
    # ZONA INTERMEDIA
    else:
        final_decision = "NO_SHOCK_MONITOR"
        reason = "Zona intermedia – no shock, continuar monitorización"
    
    # VETO FINAL – CALIDAD DE SEÑAL
    if (final_decision == "SHOCK_ADVISED" and 
        not sqi_res.get("usable", False) and
        not refractory_override):
        final_decision = "NO_SHOCK_MONITOR"
        reason = "Calidad de señal insuficiente para descarga – recolocar parches y reanalizar"
    
    # ========== 7) SCORE DETAIL PARA TRANSPARENCIA ==========
    score_detail = {
        k: {
            "raw": scores[k],
            "weighted": scores[k] * weights[k],
            "weight": weights[k],
        }
        for k in scores
    }
    
    # ========== 8) ✅ CLINICAL SUMMARY (AJUSTE 5) ==========
    clinical_summary = {
        "bpm": float(bpm),
        "instability": float(instability),
        "qrs_width_ms": float(qrs_res["qrs_width_ms"]),
        "amp_mv": float(amp_res["amp_mv"]),
        "resp_pattern": resp_res.get("resp_pattern", "NO_RESP"),
        "axis_pattern": axis_res.get("axis_pattern", "UNDETERMINED"),
        "sampen": float(caos_res.get("sampen", 0.0)),
        "sdnn": float(caos_res.get("sdnn", 0.0)),
    }
    
    # ========== 9) ✅ SIGNAL QUALITY SUMMARY ==========
    signal_quality = {
        "sqi": sqi_res["sqi"],
        "usable": sqi_res["usable"],
        "flags": sqi_res["flags"],
    }
    
    # ========== 10) ✅ REFRACTORY STATUS (AJUSTE 3) ==========
    refractory_status = {
        "time_since_last_shock": float(time_since_last_shock),
        "refractory_period": float(REFRACTORY_PERIOD_SEC),
        "in_refractory": time_since_last_shock < REFRACTORY_PERIOD_SEC,
        "override_applied": refractory_override,
    }
    
    # ========== 11) COMPONENTES COMPLETOS ==========
    components = {
        "sqi": sqi_res,
        "hr": hr_res,
        "caos": caos_res,
        "resp": resp_res,
        "qrs_width": qrs_res,
        "axis": axis_res,
        "amp": amp_res,
        "pre_arrest": pre_arrest,
    }
    
    # ========== 12) LOGGING CLÍNICO ==========
    logger.info(
        f"BPM: {bpm:.1f}, Instability: {instability:.1f}, "
        f"QRS: {qrs_res['qrs_width_ms']:.0f} ms, "
        f"Amp: {amp_res['amp_mv']:.2f} mV, "
        f"Score: {base_score:.2f}"
    )
    logger.info(f"Scores brutos: {scores}")
    logger.info(f"Ponderado: {base_score:.2f}, Umbral: {SHOCK_THRESHOLD}")
    logger.info(f"Decisión: {final_decision}")
    logger.info(f"Consistencia: {consistency.get('summary', 'N/A')}")
    logger.info(f"Confianza global: {global_conf:.3f}")
    
    if time_since_last_shock < REFRACTORY_PERIOD_SEC:
        logger.info(f"Periodo refractario: {time_since_last_shock:.0f}s / {REFRACTORY_PERIOD_SEC}s")
    
    # ========== 13) RESULTADO FINAL COMPLETO ==========
    return {
        # Decisiones principales
        "final_decision": final_decision,
        "final_score": float(base_score),
        "reason": reason,
        "timestamp": time.time(),
        
        # ✅ NUEVAS SECCIONES IMPLEMENTADAS
        "consistency_analysis": consistency,  # ✅ AJUSTE 4
        "refractory_status": refractory_status,  # ✅ AJUSTE 3
        "clinical_summary": clinical_summary,  # ✅ AJUSTE 5
        "signal_quality": signal_quality,
        "global_confidence": float(global_conf),  # ✅ AJUSTE 2
        
        # Secciones originales (preservadas)
        "components": components,
        "raw_scores": scores,
        "weights": weights,
        "score_detail": score_detail,
    }


# ============================================================
# ALIAS COMPATIBILIDAD (mantiene interfaz original)
# ============================================================

def brain_rules_v10(
    ecg_window: np.ndarray,
    fs_ecg: int,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Versión original (compatibilidad hacia atrás).
    Usa valores por defecto para nuevos parámetros.
    """
    return brain_rules_v10_final(
        ecg_window=ecg_window,
        fs_ecg=fs_ecg,
        resp_window=resp_window,
        fs_resp=fs_resp,
        time_since_last_shock=999.0,  # Nunca en refractario por defecto
        apnea_start_time=None,
    )


def decision_algoritmo_v10(
    ecg_window: np.ndarray,
    fs_ecg: int,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Alias para mantener nombre antiguo.
    """
    return brain_rules_v10(
        ecg_window=ecg_window,
        fs_ecg=fs_ecg,
        resp_window=resp_window,
        fs_resp=fs_resp,
    )


# ============================================================
# ADAPTADOR LIGERO PARA CORE V10
# ============================================================

from dea_core.brain_metrics_v10 import compute_brain_metrics_v10


def brain_rules_core_v10(
    brain_raw: Dict[str, Any],
    ecg_250: np.ndarray,
    fs: float,
) -> Dict[str, Any]:
    """
    Adaptador para el Core V10:

    - Recibe:
        brain_raw: salida de PintosBrainV10.infer_window()
                   (p_rf, p_cnn, p_ens, etc.)
        ecg_250  : ventana ECG ya remuestreada a 250 Hz
        fs       : frecuencia (250.0)

    - Devuelve:
        dict con decisión clínica básica + todas las métricas de brain_metrics_v10
    """

    # --- 1) IA pura (RF + CNN ya fusionadas en p_ens) ---
    p_rf  = float(brain_raw.get("p_rf", 0.0))
    p_cnn = float(brain_raw.get("p_cnn", 0.0))
    p_ens = float(brain_raw.get("p_ens", 0.0))

    # De momento, decisión mínima SOLO con p_ens (ya afinaremos reglas):
    #   p_ens >= 0.70  -> SHOCK
    #   p_ens <  0.70  -> NO_SHOCK
    if p_ens >= 0.70:
        decision = "SHOCK"
    else:
        decision = "NO_SHOCK"

    score_ia = 100.0 * p_ens  # score proporcional

    # --- 2) Métricas cerebrales completas (df_hz, spec_power, SQI, etc.) ---
    metrics = compute_brain_metrics_v10(ecg_250, fs)

    # --- 3) Empaquetar TODO para el Core / CSV ---
    brain_result = {
        "decision": decision,
        "score": float(score_ia),   # este es el score de REGLAS por ahora
        "p_ens": p_ens,
        "p_rf": p_rf,
        "p_cnn": p_cnn,
    }

    # Añadimos todas las métricas como claves extra
    brain_result.update(metrics)

    return brain_result


# ============================================================
# FUNCIÓN DE CONVENIENCIA PARA USO EN TIEMPO REAL
# ============================================================

def analyze_ecg_real_time(
    ecg_buffer: np.ndarray,
    fs_ecg: int,
    resp_buffer: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = None,
    shock_history: List[float] = None,
    apnea_start_time: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Función de conveniencia para análisis en tiempo real (versión completa).

    Usa brain_rules_v10_final, que trabaja directamente con señales.
    """
    # Calcular tiempo desde último shock
    time_since_last_shock = 999.0
    if shock_history and len(shock_history) > 0:
        last_shock_time = max(shock_history)
        time_since_last_shock = time.time() - last_shock_time

    # Ejecutar análisis FINAL con todas las mejoras
    return brain_rules_v10_final(
        ecg_window=ecg_buffer,
        fs_ecg=fs_ecg,
        resp_window=resp_buffer,
        fs_resp=fs_resp,
        time_since_last_shock=time_since_last_shock,
        apnea_start_time=apnea_start_time,
    )


# ============================================================
# TEST RÁPIDO
# ============================================================

if __name__ == "__main__":
    # Test con señal sintética
    fs = 250
    t = np.linspace(0, 8, fs * 8)

    # Ritmo sinusal simple
    ecg = np.zeros_like(t)
    r_peaks_times = np.arange(0.5, 8.0, 0.8)
    for rt in r_peaks_times:
        idx = int(rt * fs)
        if 3 <= idx < len(ecg) - 3:
            ecg[idx - 2 : idx + 3] = 1.0

    ecg += 0.02 * np.random.randn(len(ecg))
    resp = 0.5 * np.sin(2 * np.pi * 0.25 * t)  # ~15 rpm

    # --------- TEST VERSIÓN COMPLETA (FINAL) ----------
    print("=== TEST BRAIN RULES V10 FINAL ===")
    result_final = brain_rules_v10_final(
        ecg_window=ecg,
        fs_ecg=fs,
        resp_window=resp,
        fs_resp=fs,
        time_since_last_shock=45.2,  # En período refractario
        apnea_start_time=None,
    )

    print(f"Decisión final: {result_final['final_decision']}")
    print(f"Score final:   {result_final['final_score']:.2f}")
    print(f"Razón:         {result_final['reason']}")
    print(f"Conf. global:  {result_final.get('global_confidence', 0.0):.3f}")
    print(
        f"Consistencia:  "
        f"{result_final.get('consistency_analysis', {}).get('summary', 'N/A')}"
    )

    # --------- TEST ADAPTADOR PARA CORE V10 ----------
    print("\n=== TEST ADAPTADOR brain_rules_v10 (Core V10) ===")

    # Simulamos un brain_raw como el que devuelve PintosBrainV10.infer_window(...)
    brain_raw_dummy = {
        "p_rf": 0.72,
        "p_cnn": 0.55,
        "p_ens": 0.65,
        "qrs_ms": 160.0,  # prueba de la regla anti-flutter
        "df_hz": 5.5,
    }

    brain_result = brain_rules_v10(brain_raw_dummy)
    print(f"decision: {brain_result['decision']}")
    print(f"score:    {brain_result['score']:.1f}")
    print(f"p_ens:    {brain_result['p_ens']:.3f}")