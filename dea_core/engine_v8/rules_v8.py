#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class V8Inputs:
    """
    Entradas de la capa de reglas V8 para una ventana.
    Todas en unidades ya "humanas":

      p_ens          : probabilidad híbrida RF+CNN [0–1]
      df_hz          : frecuencia dominante (Hz)
      spec_power     : potencia relativa banda 4–10 Hz [0–1]
      amp_ptp_mv     : amplitud pico-pico (mV)
      instability    : 0–1 (historial de inestabilidad)
      sqi            : 0–1 (calidad de señal)
      rcp_flag       : True si se detecta RCP/artefacto mecánico claro
    """

    p_ens: float
    df_hz: float
    spec_power: float
    amp_ptp_mv: float
    instability: float
    sqi: float
    rcp_flag: bool


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def pintos_v8_decision(inp: V8Inputs) -> dict:
    """
    Lógica V8:
      1) VETOS DUROS  -> nunca shock (asistolia, RCP, SQI muy bajo…)
      2) SCORE        -> suma de evidencias (ML + espectro + historia)
    """
    p_ens = _clip01(inp.p_ens)
    df_hz = float(inp.df_hz)
    spec_power = _clip01(inp.spec_power)
    amp = float(inp.amp_ptp_mv)
    instability = _clip01(inp.instability)
    sqi = _clip01(inp.sqi)
    rcp = bool(inp.rcp_flag)

    veto = False
    veto_reason: str | None = None

    # ---------------- VETOS DUROS (seguridad) ----------------

    # 1) Asistolia / línea casi plana
    if amp < 0.2:
        veto = True
        veto_reason = "LOW_AMPLITUDE_ASYSTOLE"

    # 2) Calidad de señal pésima
    if not veto and sqi < 0.5:
        veto = True
        veto_reason = "LOW_SQI_NO_ANALYSIS"

    # 3) RCP / artefacto mecánico evidente
    if not veto and rcp:
        veto = True
        veto_reason = "RCP_DETECTED"

    # Si hay veto, no seguimos sumando — decisión directa
    shock_score = 0.0
    if veto:
        decision = "NO_SHOCK_VETO"
        return {
            "decision": decision,
            "shock_score": shock_score,
            "veto": True,
            "veto_reason": veto_reason,
        }

    # ---------------- SCORE DE SHOCKABILITY ----------------
    # Meta: ≥60 → SHOCK, 40–59 → REANALYZE, <40 → NO_SHOCK

    # 1) Evidencia ML (la más pesada)
    if p_ens > 0.85:
        shock_score += 50.0
    elif p_ens > 0.70:
        shock_score += 40.0
    elif p_ens > 0.55:
        shock_score += 25.0

    # 2) Frecuencia dominante (df_hz)
    #    NUEVA LÓGICA:
    #      df < 1.0 Hz        → resta 20 (imposible FV/TV, más bien asistolia/artefacto lento)
    #      1.0–2.99 Hz        → neutro (0)
    #      ≥3.0 Hz            → suma 20 (rango típico FV/TV rápida)
    if df_hz < 1.0:
        shock_score -= 20.0
    elif df_hz >= 3.0:
        shock_score += 20.0
    # Entre 1.0 y 2.99 Hz → 0 puntos (ni suma ni resta)

    # 3) Potencia espectral en banda 4–10 Hz
    if spec_power > 0.60:
        shock_score += 15.0
    elif spec_power > 0.40:
        shock_score += 10.0

    # 4) Historial de inestabilidad (instability_score)
    if instability > 0.70:
        shock_score += 20.0
    elif instability > 0.40:
        shock_score += 10.0

    # ---------------- DECISIÓN FINAL ----------------
    if shock_score >= 60.0:
        decision = "SHOCK_ADVISED"
    elif shock_score >= 40.0:
        decision = "REANALYZE"
    else:
        decision = "NO_SHOCK"

    return {
        "decision": decision,
        "shock_score": float(shock_score),
        "veto": False,
        "veto_reason": None,
    }