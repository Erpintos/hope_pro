# dea_core/engine_v10/blocks/bloque_pre_paro_v10.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BLOQUE PRE-PARO V10 (Detector de muerte inminente / RCP)
========================================================
Objetivo: detectar escenario de pre-paro para recomendar RCP y vetar shock.

Idea clínica (conservadora):
  - Bradicardia marcada + respiración agónica (4–8 rpm) o apnea clara
  - Ritmo relativamente organizado (caos no alto)
  - Contacto OK (no lead-off)
Salida:
  - pre_paro_detected: bool
  - score_pre_paro: int [-3..0] (SOLO VETO / seguridad)
  - rcp_recommended: bool
  - confidence: 0..100
  - flags + métricas
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
import numpy as np


def _clamp(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v)))


def _sf(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _si(x: Any) -> Optional[int]:
    try:
        v = int(x)
        return v
    except Exception:
        return None


def bloque_pre_paro_v10(
    hr_bpm: Optional[float] = None,
    rr_ms_valid: Optional[List[float]] = None,  # opcional por si quieres usarlo luego
    resp_rpm: Optional[float] = None,
    resp_confidence: Optional[float] = None,    # 0..100
    score_resp_rate: Optional[int] = None,      # negativo si resp eficaz
    score_caos: Optional[float] = None,         # -3..+3
    instability: Optional[float] = None,        # 0..1
    score_impedance: Optional[int] = None,      # -3..0
    contact_state: Optional[str] = None,        # GOOD/DEGRADED/LEAD_OFF/UNKNOWN
    sqi: Optional[float] = None,                # 0..1 (opcional)
) -> Dict[str, Any]:
    flags: List[str] = []

    hr = _sf(hr_bpm)
    rpm = _sf(resp_rpm)
    rconf = _sf(resp_confidence)
    caos = _sf(score_caos)
    inst = _sf(instability)
    simp = _si(score_impedance)
    sresp = _si(score_resp_rate)
    s_sqi = _sf(sqi)

    # Validaciones mínimas
    if hr is None and rpm is None and caos is None and inst is None:
        return {
            "pre_paro_detected": False,
            "rcp_recommended": False,
            "score_pre_paro": 0,
            "confidence": 0.0,
            "flags": ["PREPARO_NO_INPUTS"],
            "metrics": {},
        }

    # Contacto: si lead-off, no se diagnostica pre-paro (solo calidad)
    if contact_state == "LEAD_OFF" or (simp is not None and simp <= -3):
        return {
            "pre_paro_detected": False,
            "rcp_recommended": False,
            "score_pre_paro": 0,
            "confidence": 0.0,
            "flags": ["PREPARO_BLOCKED_LEAD_OFF"],
            "metrics": {
                "hr_bpm": hr,
                "resp_rpm": rpm,
                "score_caos": caos,
                "instability": inst,
                "score_impedance": simp,
                "contact_state": contact_state,
                "sqi": s_sqi,
            },
        }

    # ---------
    # 1) Bradicardia (core)
    # ---------
    brady = False
    if hr is not None:
        if hr < 45.0:
            brady = True
            flags.append("PREPARO_BRADY_STRONG")
        elif hr < 50.0:
            brady = True
            flags.append("PREPARO_BRADY")
        else:
            flags.append("PREPARO_NO_BRADY")
    else:
        flags.append("PREPARO_NO_HR")

    # ---------
    # 2) Respiración (agonía / apnea)
    # ---------
    resp_agonal = False
    resp_apnea = False
    resp_valid = (rpm is not None and rconf is not None and rconf >= 40.0)

    if resp_valid:
        if 4.0 <= rpm < 8.0 and rconf >= 55.0:
            resp_agonal = True
            flags.append("PREPARO_RESP_AGONAL")
        elif rpm < 6.0 and rconf >= 60.0:
            resp_apnea = True
            flags.append("PREPARO_RESP_APNEA_OR_VERY_SLOW")
        elif 8.0 <= rpm <= 30.0 and rconf >= 65.0:
            flags.append("PREPARO_RESP_EFFECTIVE")
        else:
            flags.append("PREPARO_RESP_UNCERTAIN")
    else:
        flags.append("PREPARO_NO_RESP_OR_LOW_CONF")

    # Si score_resp_rate existe, úsalo como pista (negativo = resp eficaz clara)
    if sresp is not None:
        if sresp <= -2:
            flags.append("PREPARO_RESP_VETO_STRONG_PRESENT")
        elif sresp == -1:
            flags.append("PREPARO_RESP_VETO_WEAK_PRESENT")

    # ---------
    # 3) Organización (no FV clara)
    # ---------
    organized = True  # por defecto, no asumimos FV
    if caos is not None:
        if caos >= 1.5:
            organized = False
            flags.append("PREPARO_CHAOS_HIGH")
        elif caos >= 0.75:
            organized = False
            flags.append("PREPARO_CHAOS_MODERATE")
        else:
            flags.append("PREPARO_CHAOS_LOW_OR_NEUTRAL")
    else:
        flags.append("PREPARO_NO_CHAOS")

    if inst is not None:
        if inst >= 0.70:
            organized = False
            flags.append("PREPARO_INSTABILITY_HIGH")
        elif inst >= 0.55:
            organized = False
            flags.append("PREPARO_INSTABILITY_MODERATE")
        else:
            flags.append("PREPARO_INSTABILITY_LOW_OR_NEUTRAL")
    else:
        flags.append("PREPARO_NO_INSTABILITY")

    # SQI si está: evita diagnóstico si señal muy mala
    if s_sqi is not None:
        if s_sqi < 0.25:
            flags.append("PREPARO_SQI_TOO_LOW")
            return {
                "pre_paro_detected": False,
                "rcp_recommended": False,
                "score_pre_paro": 0,
                "confidence": 0.0,
                "flags": flags,
                "metrics": {
                    "hr_bpm": hr,
                    "resp_rpm": rpm,
                    "resp_confidence": rconf,
                    "score_resp_rate": sresp,
                    "score_caos": caos,
                    "instability": inst,
                    "score_impedance": simp,
                    "contact_state": contact_state,
                    "sqi": s_sqi,
                },
            }

    # ---------
    # Decisión PRE-PARO (conservadora)
    # ---------
    # Requiere: brady + (agonal o apnea) + NO caos alto
    pre_paro = bool(brady and (resp_agonal or resp_apnea) and organized)

    # Score: solo veta shock si detectamos pre-paro con confianza suficiente
    score = 0
    rcp = False

    if pre_paro:
        score = -3
        rcp = True
        flags.append("PREPARO_DETECTED")
    else:
        flags.append("PREPARO_NOT_DETECTED")

    # ---------
    # Confianza
    # ---------
    conf = 35.0
    if hr is not None:
        conf += 25.0
        if hr < 45.0:
            conf += 10.0
    if resp_valid:
        conf += 20.0
        conf += _clamp((rconf - 40.0) / 60.0, 0.0, 1.0) * 10.0
    if caos is not None or inst is not None:
        conf += 10.0
    if simp is not None:
        # impedancia buena sube confianza en el diagnóstico
        if simp == 0:
            conf += 8.0
        elif simp == -1:
            conf += 2.0
        elif simp <= -2:
            conf -= 8.0

    conf = _clamp(conf, 0.0, 98.0)

    # Si no detectamos pre-paro, baja confianza explícita
    if not pre_paro:
        conf = _clamp(conf * 0.65, 0.0, 80.0)

    return {
        "pre_paro_detected": bool(pre_paro),
        "rcp_recommended": bool(rcp),
        "score_pre_paro": int(score),   # [-3..0]
        "confidence": float(conf),      # 0..100
        "flags": flags,
        "metrics": {
            "hr_bpm": hr,
            "resp_rpm": rpm,
            "resp_confidence": rconf,
            "score_resp_rate": sresp,
            "score_caos": caos,
            "instability": inst,
            "score_impedance": simp,
            "contact_state": contact_state,
            "sqi": s_sqi,
        },
    }
