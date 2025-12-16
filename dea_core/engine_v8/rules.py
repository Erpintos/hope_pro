#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import numpy as np


# =========================
#  ENUM DECISIÓN V8
# =========================

class V8Decision(Enum):
    NO_SHOCK = "NO_SHOCK"
    SHOCK = "SHOCK"
    REANALYZE = "REANALYZE"  # zona ámbar / repetir análisis


# =========================
#  INPUTS V8
# =========================

@dataclass
class V8Inputs:
    """
    Entradas de alto nivel para la CAPA 3 (ENGINE RULES V8).

    - t0:    inicio de la ventana (segundos, solo para logging)
    - p_rf:  prob RF (0–1)
    - p_cnn: prob CNN (0–1)
    - p_ens: prob híbrida (0–1), p_ens = α*RF + (1-α)*CNN
    - df_hz: frecuencia dominante (Hz) en la ventana (ECG ya a 250 Hz)
    - spec_power: potencia relativa en 4–10 Hz (0–1)
    - instability_score: 0–1, historial de inestabilidad (0 estable, 1 muy inestable)
    - sqi:  índice de calidad de señal (0–1)
    - rcp_suspected: True si se sospecha RCP/artefacto mecánico
    """

    t0: float
    p_rf: float
    p_cnn: float
    p_ens: float
    df_hz: float
    spec_power: float
    instability_score: float = 0.0
    sqi: float = 1.0
    rcp_suspected: bool = False


# =========================
#  FFT / ESPECTRO
# =========================

def compute_df_and_power(sig: np.ndarray, fs: float) -> Tuple[float, float]:
    """
    Frecuencia dominante (Hz) y potencia relativa en 4–10 Hz.

    - Quita DC (media)
    - Aplica ventana de Hann (reduce leakage)
    - Permite ver df_hz también en <1 Hz para poder penalizar ritmos lentos
      (<1 Hz → -20 puntos en scoring).

    Devuelve:
        df_hz      : frecuencia dominante (Hz) >= ~0.25
        spec_power : potencia relativa en 4–10 Hz (0–1)
    """
    sig = np.asarray(sig, dtype=np.float32).flatten()
    n = len(sig)
    if n < 8:
        return 0.0, 0.0

    # 1) Quitar DC
    sig = sig - float(np.mean(sig))

    # 2) Ventana de Hann
    window = np.hanning(n).astype(np.float32)
    sig_win = sig * window

    # 3) Normalizar por energía (opcional pero hace potencias comparables)
    std = float(np.std(sig_win) + 1e-9)
    sig_win = sig_win / std

    # 4) FFT real
    fft = np.fft.rfft(sig_win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag2 = np.abs(fft) ** 2

    # 5) Ignorar solo DC y frecuencias ultra-bajas (<0.25 Hz)
    valid_mask = freqs >= 0.25
    if not np.any(valid_mask):
        return 0.0, 0.0

    valid_freqs = freqs[valid_mask]
    valid_mag2 = mag2[valid_mask]

    total_power = float(np.sum(valid_mag2) + 1e-12)

    # Frecuencia dominante (entre 0.25 Hz y Nyquist)
    idx_peak = int(np.argmax(valid_mag2))
    df_hz = float(valid_freqs[idx_peak])

    # Potencia relativa en banda 4–10 Hz
    band_mask = (valid_freqs >= 4.0) & (valid_freqs <= 10.0)
    if np.any(band_mask):
        band_power = float(np.sum(valid_mag2[band_mask]))
        spec_power = band_power / total_power
    else:
        spec_power = 0.0

    return df_hz, spec_power


# =========================
#  SCORING HELPERS
# =========================

def _score_ml(p_ens: float) -> int:
    """
    Tabla de puntos para p_ens (probabilidad híbrida RF+CNN).

    Rango p_ens     → puntos ML
    0.00 – 0.30     → 0
    0.31 – 0.40     → 10
    0.41 – 0.50     → 20
    0.51 – 0.60     → 30
    0.61 – 0.70     → 40
    0.71 – 0.80     → 50
    0.81 – 0.90     → 60
    > 0.90          → 70
    """
    p = float(p_ens)

    if p <= 0.30:
        return 0
    if p <= 0.40:
        return 10
    if p <= 0.50:
        return 20
    if p <= 0.60:
        return 30
    if p <= 0.70:
        return 40
    if p <= 0.80:
        return 50
    if p <= 0.90:
        return 60
    return 70


def _score_hz(df_hz: float, p_ens: float) -> int:
    """
    Bonus/penalización por frecuencia dominante:

    - Si df_hz < 1.0 Hz → -20 puntos  (imposible shock: asistolia / artefacto lento)
    - Si 1.0 ≤ df_hz < 3.0 Hz → 0 puntos  (no ayuda ni suma ni resta)

    - Si df_hz ≥ 3.0 Hz:
        · Si 0.60 ≤ p_ens < 0.80  → +10 puntos
        · Si p_ens ≥ 0.80        → +20 puntos
        · Si p_ens < 0.60        → +0 puntos (ML no está lo bastante convencido)
    """
    df = float(df_hz)
    p = float(p_ens)

    # Penalización dura por <1 Hz
    if df < 1.0:
        return -20

    # Zona intermedia 1–3 Hz → neutro (0)
    if df < 3.0:
        return 0

    # df >= 3.0 Hz → bonus según confianza ML
    if p >= 0.80:
        return 20
    if p >= 0.60:
        return 10
    return 0


def _score_instability(instability_score: float) -> int:
    """
    Historial de inestabilidad (0–1):

    - <0.3  → 0 (estable)
    - 0.3–0.7 → +10 (algo inestable)
    - >0.7 → +20 (muy inestable: PVCs, TV no sostenida, etc.)
    """
    s = float(instability_score)
    if s <= 0.30:
        return 0
    if s <= 0.70:
        return 10
    return 20


def _has_veto(inputs: V8Inputs) -> Tuple[bool, str]:
    """
    Reglas de veto duro (seguridad absoluta).
    Si se activa un veto, JAMÁS se recomienda shock en esa ventana.
    """
    # RCP sospechada → no shocks mientras lo están tocando
    if inputs.rcp_suspected:
        return True, "RCP_SUSPECTED"

    # Calidad de señal pésima → mejor reanalizar / revisar electrodos
    if inputs.sqi < 0.30:
        return True, "SQI_LOW"

    return False, ""


# =========================
#  REGLA PRINCIPAL V8
# =========================

def pintos_v8_decision(inputs: V8Inputs) -> Tuple[V8Decision, Dict[str, float]]:
    """
    Regla de decisión V8 (CAPA 3):

    - Usa:
      · p_ens (score_ml)
      · df_hz + p_ens (bonus Hz)
      · instability_score (historial)

    - Añade vetos duros:
      · RCP
      · SQI muy bajo

    Devuelve:
        (decision, debug_dict)
    """
    # 1) Vetos de seguridad
    veto, veto_reason = _has_veto(inputs)
    if veto:
        debug = {
            "p_rf": inputs.p_rf,
            "p_cnn": inputs.p_cnn,
            "p_ens": inputs.p_ens,
            "df_hz": inputs.df_hz,
            "spec_power": inputs.spec_power,
            "instability_score": inputs.instability_score,
            "sqi": inputs.sqi,
            "score_ml": 0.0,
            "score_hz": 0.0,
            "score_inst": 0.0,
            "score_total": 0.0,
            "veto": 1.0,
            "veto_reason": veto_reason,
        }
        # En caso de veto, lo más razonable es REANALYZE
        return V8Decision.REANALYZE, debug

    # 2) Scoring
    score_ml = _score_ml(inputs.p_ens)
    score_hz = _score_hz(inputs.df_hz, inputs.p_ens)
    score_inst = _score_instability(inputs.instability_score)

    score_total = score_ml + score_hz + score_inst

    # 3) Umbrales de decisión
    #    - score_total ≥ 60 → SHOCK
    #    - 40 ≤ score_total < 60 → REANALYZE (zona ámbar)
    #    - < 40 → NO_SHOCK
    if score_total >= 60:
        decision = V8Decision.SHOCK
    elif score_total >= 40:
        decision = V8Decision.REANALYZE
    else:
        decision = V8Decision.NO_SHOCK

    debug = {
        "p_rf": inputs.p_rf,
        "p_cnn": inputs.p_cnn,
        "p_ens": inputs.p_ens,
        "df_hz": inputs.df_hz,
        "spec_power": inputs.spec_power,
        "instability_score": inputs.instability_score,
        "sqi": inputs.sqi,
        "score_ml": float(score_ml),
        "score_hz": float(score_hz),
        "score_inst": float(score_inst),
        "score_total": float(score_total),
        "veto": 0.0,
        "veto_reason": veto_reason,
    }

    return decision, debug