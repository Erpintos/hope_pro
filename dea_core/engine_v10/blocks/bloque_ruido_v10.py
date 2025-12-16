# ============================================================
# BLOQUE RUIDO V10.1 (mV real)  - COMPLETO Y AUTÓNOMO
#   - Identifica tipo(s) de ruido: BASELINE / MUSCLE / POWERLINE / ARTIFACT / MIXED / CLEAN
#   - Devuelve score_noise (SOLO VETO): [-3..0]
#   - composite 0..1 (1 = peor)
#   - confidence 0..100 (consistencia / plausibilidad)
#   - clinical_impact: LOW / MEDIUM / HIGH / CRITICAL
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
    if x.size < int(max(128, fs * 1.5)):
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

def _powerline_db_ratio(x: np.ndarray, fs: float, mains_hz: float) -> float:
    """
    dB relativo: 10*log10(P(mains±1Hz)/P(0.5-40Hz))
    Valores "menos negativos" => más powerline (peor).
    """
    p_total = _bandpower_welch(x, fs, 0.5, 40.0)
    p_pl    = _bandpower_welch(x, fs, max(0.5, mains_hz - 1.0), mains_hz + 1.0)
    if p_total <= 1e-12 or p_pl <= 1e-12:
        return -120.0
    return float(10.0 * np.log10(p_pl / p_total))


# -----------------------------
# 1) Baseline wander (mV)
# -----------------------------

def compute_baseline_wander(ecg_window: np.ndarray, fs: float) -> float:
    """
    Medida simple y robusta (mV): RMS de la banda 0.0–0.5 Hz
    (baseline wander típico por respiración/movimiento de electrodo).
    """
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    if w.size < int(max(128, fs * 1.5)):
        return 0.0

    # Potencia baseline vs ancho de banda baseline -> aproximamos RMS baseline
    p_base = _bandpower_welch(w, fs, 0.0, 0.5)  # mV^2/Hz integrado -> mV^2
    baseline_rms = np.sqrt(max(0.0, p_base))
    return float(baseline_rms)


# -----------------------------
# 2) Muscle noise ratio (EMG)
# -----------------------------

def compute_muscle_noise_ratio(ecg_window: np.ndarray, fs: float) -> float:
    """
    Ratio EMG: P(20–40 Hz) / P(0.5–40 Hz)  -> 0..1 aprox
    """
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    if w.size < int(max(128, fs * 1.5)):
        return 0.0

    p_total = _bandpower_welch(w, fs, 0.5, 40.0)
    p_emg   = _bandpower_welch(w, fs, 20.0, 40.0)
    return float(_clamp(_safe_ratio(p_emg, p_total), 0.0, 1.0))


# -----------------------------
# 3) Powerline interference (50/60)
# -----------------------------

def compute_powerline_interference(ecg_window: np.ndarray, fs: float) -> Tuple[float, float]:
    """
    Devuelve (pl_50_db, pl_60_db) en dB relativos a P(0.5–40).
    Umbral típico de “significativo”: > -20 dB (tu analista).
    """
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    if w.size < int(max(128, fs * 1.5)):
        return -120.0, -120.0
    return _powerline_db_ratio(w, fs, 50.0), _powerline_db_ratio(w, fs, 60.0)


# -----------------------------
# 4) Transient artifacts (cuenta)
# -----------------------------

def detect_transient_artifacts(ecg_window: np.ndarray, fs: float) -> int:
    """
    Cuenta transitorios por pendiente extrema (derivada) + amplitud anómala.
    Es un detector “barato” pero útil para flags.
    """
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]
    if w.size < int(max(128, fs * 1.5)):
        return 0

    # derivada (mV/s)
    d = np.diff(w) * float(fs)
    if d.size == 0:
        return 0

    # umbral robusto
    mad = np.median(np.abs(d - np.median(d))) + 1e-9
    thr = 12.0 * mad  # agresivo = solo picos claros

    hits = np.where(np.abs(d) > thr)[0]
    if hits.size == 0:
        return 0

    # agrupar eventos cercanos (clusters) para no contar ráfagas como 100 eventos
    min_sep = int(0.12 * fs)  # 120 ms
    count = 1
    last = int(hits[0])
    for idx in hits[1:]:
        if int(idx) - last >= min_sep:
            count += 1
            last = int(idx)

    return int(count)


# -----------------------------
# 5) Composite noise 0..1 (1 peor)
# -----------------------------

def compute_composite_noise(
    baseline_rms_mv: float,
    muscle_ratio: float,
    powerline_db: float,
    transients: int,
) -> float:
    """
    Fusión jerárquica suave:
      - POWERLINE manda (más impacto para mediciones espectrales)
      - EMG después
      - Baseline después
      - Transients penaliza si hay varios
    Devuelve 0..1
    """
    # Normalizaciones (tú puedes recalibrar con datos)
    # baseline: 0.05mV (ok) -> 0 ; 0.50mV (mal) -> 1
    b = _clamp((baseline_rms_mv - 0.05) / (0.50 - 0.05), 0.0, 1.0)

    # EMG ratio: 0.15 (ok) -> 0 ; 0.50 (mal) -> 1
    m = _clamp((muscle_ratio - 0.15) / (0.50 - 0.15), 0.0, 1.0)

    # powerline_db: -40 (ok) -> 0 ; -15 (mal) -> 1  (menos negativo = peor)
    p = _clamp((powerline_db - (-40.0)) / ((-15.0) - (-40.0)), 0.0, 1.0)

    # transients: 0..6 -> 0..1
    t = _clamp(transients / 6.0, 0.0, 1.0)

    # Jerarquía (suma ponderada)
    composite = (0.45 * p) + (0.30 * m) + (0.15 * b) + (0.10 * t)
    return float(_clamp(composite, 0.0, 1.0))


# -----------------------------
# 6) Tabla de score_noise (VETO)
# -----------------------------

def noise_score_table_veto(composite: float) -> int:
    """
    SOLO VETA: devuelve [-3..0]
      0     = limpio / no penalizar
      -1/-2/-3 = penalización creciente
    """
    if composite is None or not np.isfinite(composite):
        return 0
    c = float(composite)
    if c < 0.20:
        return 0
    elif c < 0.40:
        return -1
    elif c < 0.70:
        return -2
    else:
        return -3


# -----------------------------
# 7) Confianza (0..100)
# -----------------------------

def compute_noise_confidence(res: Dict[str, Any]) -> float:
    """
    Confianza basada en:
      - si potencia total es razonable (implícito por métricas)
      - consistencia: si hay un tipo dominante (más confianza en el diagnóstico de ruido)
      - penaliza señales extrañas (LPM absurdo NO aquí; eso es del velocímetro)
    """
    conf = 92.0

    # Si hay MIXED, es más difícil afirmar causa única
    if res.get("noise_type") == "MIXED":
        conf *= 0.80

    # Muchísimos transients => diagnosis clara (hay artefacto), pero medición mala
    trans = int(res.get("transient_count", 0))
    if trans >= 6:
        conf *= 0.75

    # Powerline fuerte => diagnóstico claro, pero señal útil baja
    pl = float(res.get("powerline_dom_db", -120.0))
    if pl > -20.0:
        conf *= 0.80

    # EMG fuerte => señal sucia
    mr = float(res.get("muscle_noise_ratio", 0.0))
    if mr > 0.50:
        conf *= 0.75

    return float(np.clip(conf, 0.0, 100.0))


# -----------------------------
# 8) Impacto clínico (LOW..CRITICAL)
# -----------------------------

def assess_clinical_impact(score_noise: int, composite: float) -> str:
    """
    Impacto: qué tanto invalida mediciones del resto de bloques.
    """
    if score_noise == 0 and composite < 0.25:
        return "LOW"
    if score_noise == -1:
        return "MEDIUM"
    if score_noise == -2:
        return "HIGH"
    return "CRITICAL"


def _decide_noise_type(flags: List[str]) -> str:
    types = []
    if "NOISE_HIGH_BASELINE_WANDER" in flags:
        types.append("BASELINE")
    if "NOISE_HIGH_MUSCLE" in flags:
        types.append("MUSCLE")
    if "NOISE_POWERLINE_INTERFERENCE" in flags:
        types.append("POWERLINE")
    if "NOISE_TRANSIENT_ARTIFACTS" in flags:
        types.append("ARTIFACT")

    if len(types) == 0:
        return "CLEAN"
    if len(types) == 1:
        return types[0]
    return "MIXED"


# -----------------------------
# BLOQUE RUIDO V10.1 (principal)
# -----------------------------

def bloque_ruido_v10_1(
    ecg_window: np.ndarray,
    fs: float = 250.0,
    sqi_struct: Optional[Dict[str, Any]] = None,  # reservado (impedancia/movimiento) para futuro
) -> Dict[str, Any]:
    """
    BLOQUE RUIDO V10.1

    Devuelve:
      - baseline_wander_mv (RMS banda 0-0.5)
      - muscle_noise_ratio (P20-40 / P0.5-40)
      - powerline_50hz_db, powerline_60hz_db, powerline_dom_db
      - transient_count
      - noise_composite_score (0..1)
      - score_noise (SOLO VETO) [-3..0]
      - confidence (0..100)
      - noise_type (CLEAN/BASELINE/MUSCLE/POWERLINE/ARTIFACT/MIXED)
      - clinical_impact (LOW/MEDIUM/HIGH/CRITICAL)
      - flags
    """
    flags: List[str] = []
    w = _ensure_1d(ecg_window)
    w = w[np.isfinite(w)]

    if w.size < int(max(128, fs * 1.5)):
        return {
            "baseline_wander_mv": 0.0,
            "muscle_noise_ratio": 0.0,
            "powerline_50hz_db": -120.0,
            "powerline_60hz_db": -120.0,
            "powerline_dom_db": -120.0,
            "transient_count": 0,
            "noise_composite_score": 0.0,
            "score_noise": 0,
            "confidence": 0.0,
            "flags": ["NOISE_TOO_SHORT_OR_EMPTY"],
            "noise_type": "CLEAN",
            "clinical_impact": "LOW",
        }

    # 1) Baseline
    baseline = compute_baseline_wander(w, fs)
    if baseline > 0.50:
        flags.append("NOISE_HIGH_BASELINE_WANDER")

    # 2) EMG
    muscle_ratio = compute_muscle_noise_ratio(w, fs)
    if muscle_ratio > 0.30:
        flags.append("NOISE_HIGH_MUSCLE")

    # 3) Powerline
    pl50, pl60 = compute_powerline_interference(w, fs)
    pl_dom = max(pl50, pl60)
    if pl_dom > -20.0:
        flags.append("NOISE_POWERLINE_INTERFERENCE")

    # 4) Transients
    transients = detect_transient_artifacts(w, fs)
    if transients > 3:
        flags.append("NOISE_TRANSIENT_ARTIFACTS")

    # 5) Composite 0..1
    composite = compute_composite_noise(
        baseline_rms_mv=baseline,
        muscle_ratio=muscle_ratio,
        powerline_db=pl_dom,
        transients=transients,
    )

    # 6) Score (VETO)
    score_noise = noise_score_table_veto(composite)

    # 7) Tipo
    noise_type = _decide_noise_type(flags)

    # 8) Confianza + impacto
    res_tmp = {
        "noise_type": noise_type,
        "transient_count": transients,
        "powerline_dom_db": pl_dom,
        "muscle_noise_ratio": muscle_ratio,
    }
    confidence = compute_noise_confidence(res_tmp)
    clinical_impact = assess_clinical_impact(score_noise, composite)

    return {
        "baseline_wander_mv": float(baseline),
        "muscle_noise_ratio": float(muscle_ratio),
        "powerline_50hz_db": float(pl50),
        "powerline_60hz_db": float(pl60),
        "powerline_dom_db": float(pl_dom),
        "transient_count": int(transients),
        "noise_composite_score": float(composite),
        "score_noise": int(score_noise),          # [-3..0] SOLO VETO
        "confidence": float(confidence),          # 0..100
        "flags": flags,
        "noise_type": str(noise_type),
        "clinical_impact": str(clinical_impact),
    }