#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple

import numpy as np


@dataclass
class V8State:
    """
    Estado mínimo V8P para histéresis / memoria corta.
    """
    shock_run: int = 0      # ventanas seguidas con patrón peligroso
    clean_run: int = 0      # ventanas seguidas limpias
    last_decision: str = "NO_SHOCK"


# ----------------------------------------------------
# HELPERS ESPECTRALES / MÉTRICAS
# ----------------------------------------------------

def _safe_amp_ptp(sig: np.ndarray) -> float:
    sig = np.asarray(sig, dtype=np.float32).flatten()
    if sig.size < 4:
        return 0.0
    return float(np.max(sig) - np.min(sig))


def _spectral_metrics(ecg_250: np.ndarray, fs: float) -> Tuple[float, float, float]:
    """
    Devuelve:
      - df_hz          : frecuencia dominante (Hz)
      - pow_rel_4_10   : potencia relativa en banda 4–10 Hz
      - spec_entropy   : entropía espectral (bits)
    """
    sig = np.asarray(ecg_250, dtype=np.float32).flatten()
    n = sig.size
    if n < int(1.0 * fs):
        return 0.0, 0.0, 0.0

    sig = sig - float(np.mean(sig))

    fft = np.fft.rfft(sig)
    pow_spec = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total_power = float(np.sum(pow_spec) + 1e-12)
    if total_power <= 0.0:
        return 0.0, 0.0, 0.0

    # Frecuencia dominante
    k_df = int(np.argmax(pow_spec))
    df_hz = float(freqs[k_df])

    # Potencia relativa 4–10 Hz
    band_mask = (freqs >= 4.0) & (freqs <= 10.0)
    band_power = float(np.sum(pow_spec[band_mask]))
    pow_rel_4_10 = float(band_power / total_power)

    # Entropía espectral (no normalizada, en bits)
    p = pow_spec / total_power
    p = p[p > 0]
    spec_entropy = float(-np.sum(p * np.log2(p)))

    return df_hz, pow_rel_4_10, spec_entropy


def _instability_from_state(state: V8State) -> float:
    """
    Instabilidad simple basada en historial reciente.
    0 → todo limpio
    1 → muchas ventanas peligrosas seguidas
    """
    span = state.shock_run + state.clean_run
    if span <= 0:
        return 0.0
    frac = state.shock_run / float(span)
    return float(np.clip(frac, 0.0, 1.0))


# ----------------------------------------------------
# VETOS (GATES DUROS)
# ----------------------------------------------------

def _veto_asystole(amp_ptp: float) -> bool:
    """
    Veto asistolia / amplitud ridícula.
    """
    return amp_ptp < 0.2  # mV aprox. en tu escala normalizada


def _veto_placeholder() -> bool:
    """
    Sitio para SQI/RCP cuando los tengamos.
    De momento, no veta nada.
    """
    return False


# ----------------------------------------------------
# SCORE V8P (FUERZA + CONTEXTO + ELEFANTE)
# ----------------------------------------------------

def _compute_v8_score(
    p_ens: float,
    df_hz: float,
    pow_rel_4_10: float,
    spec_entropy: float,
    instability_score: float,
    qrs_ms: float,
) -> Tuple[float, int]:
    """
    Calcula score V8P.
    """
    score = 0.0
    qrs_points = 0

    # 1) ML (RF+CNN ensamblado)
    if p_ens > 0.85:
        score += 65.0  # Disparo directo
    elif p_ens > 0.70:
        score += 40.0
    elif p_ens > 0.55:
        score += 25.0

    # 2) Espectral
    spectral_evidence = False
    if 3.5 <= df_hz <= 8.5:
        score += 15.0
        spectral_evidence = True

    if pow_rel_4_10 >= 0.5:
        score += 15.0
        spectral_evidence = True

    # 3) Contexto temporal
    if instability_score >= 0.70:
        score += 20.0
    elif instability_score >= 0.40:
        score += 10.0

    # 4) Elefante: entropía baja = FV (energía concentrada)
    entropy_indicates_vf = (spec_entropy < 5.5) and (spec_entropy > 2.0)

    is_chaotic = (
        entropy_indicates_vf or
        spectral_evidence or
        (instability_score > 0.6) or
        (p_ens > 0.85)
    )

    # Juez QRS
    if qrs_ms > 120:
        score += 15.0
        qrs_points = 15

    elif qrs_ms < 90:
        if is_chaotic:
            qrs_points = 0
        else:
            score -= 10.0
            qrs_points = -10
    else:
        qrs_points = 0

    return float(score), qrs_points


# ----------------------------------------------------
# FUNCIÓN PRINCIPAL: v8_step
# ----------------------------------------------------

def v8_step(
    ecg_250: np.ndarray,
    fs: float,
    probs: Dict[str, float],
    state: V8State,
    qrs_ms: float = 0.0,
) -> Tuple[str, V8State, Dict[str, Any]]:
    """
    Paso único V8P sobre UNA ventana (8 s a 250 Hz).
    """
    fs = float(fs)
    sig = np.asarray(ecg_250, dtype=np.float32).flatten()

    # Probabilidades híbridas
    p_rf = float(probs.get("p_rf", 0.0))
    p_cnn = float(probs.get("p_cnn", 0.0))
    p_ens = float(probs.get("p_ens", 0.0))

    # Amplitud últimos 4 s
    n_4s = int(4.0 * fs)
    if sig.size >= n_4s:
        seg_4s = sig[-n_4s:]
    else:
        seg_4s = sig
    amp_4s = _safe_amp_ptp(seg_4s)

    # Métricas espectrales
    df_hz, pow_rel_4_10, spec_entropy = _spectral_metrics(sig, fs)

    # Inestabilidad
    instability_score = _instability_from_state(state)

    # Vetos duros
    veto = False
    if _veto_asystole(amp_4s):
        veto = True
    if _veto_placeholder():
        veto = True

    # Score
    score, qrs_points = _compute_v8_score(
        p_ens=p_ens,
        df_hz=df_hz,
        pow_rel_4_10=pow_rel_4_10,
        spec_entropy=spec_entropy,
        instability_score=instability_score,
        qrs_ms=qrs_ms,
    )

    # Zonas para debug
    if veto:
        label_zone = "VETO"
    elif score >= 60.0:
        label_zone = "RED"
    elif score >= 55.0:
        label_zone = "GREY_ZONE"
    elif score >= 30.0:
        label_zone = "AMBER"
    else:
        label_zone = "GREEN"

    # Decisión final
    if veto:
        decision = "NO_SHOCK"
    elif score >= 60.0:
        decision = "SHOCK_ADVISED"
    elif score >= 55.0:
        if state.last_decision == "SHOCK_ADVISED":
            decision = "SHOCK_ADVISED"
        else:
            decision = "NO_SHOCK"
    else:
        decision = "NO_SHOCK"

    # Actualizar estado
    if decision == "SHOCK_ADVISED":
        state.shock_run += 1
        state.clean_run = 0
    else:
        state.clean_run += 1
        state.shock_run = 0

    state.last_decision = decision

    dbg = {
        "p_rf": p_rf,
        "p_cnn": p_cnn,
        "p_ens": p_ens,
        "amp_4s": amp_4s,
        "df_hz": df_hz,
        "pow_rel_4_10": pow_rel_4_10,
        "spec_entropy": spec_entropy,
        "qrs_ms": qrs_ms,
        "qrs_points": qrs_points,
        "instability": instability_score,
        "score": score,
        "label_zone": label_zone,
        "last_decision": state.last_decision,
    }

    return decision, state, dbg