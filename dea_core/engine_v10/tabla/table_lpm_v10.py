#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np


def table_lpm_v10(lpm: Optional[float], confidence: Optional[float] = 1.0) -> Dict[str, Any]:
    """
    TABLA LPM V10 -> score_raw (-3..+3) y score_weighted (por confianza).
    No decide SHOCK/NO_SHOCK. Solo baremo.

    Tabla:
      <40   -> -3 (bradicardia extrema / casi asistolia)
      40-60 -> -2 (bradicardia)
      60-100-> -1 (normal)
      100-150->0  (taquicardia sinusal / SVT)
      150-180->+1 (zona peligrosa)
      >=180 -> +3 (muy sospechoso TV/FV)

    Protecciones:
      >350 -> invalida (artefacto) score 0
      <20  -> invalida (extremo bajo) score 0
    """

    flags: List[str] = []

    if confidence is None or not np.isfinite(float(confidence)):
        confidence = 0.0
    conf = float(np.clip(float(confidence), 0.0, 1.0))

    if lpm is None or not np.isfinite(float(lpm)) or float(lpm) <= 0:
        return {
            "metric": "LPM",
            "value": 0.0,
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": 0.0,
            "interpretation": "LPM_INVALID",
            "flags": ["LPM_INVALID"],
        }

    v = float(lpm)

    if v > 350.0:
        return {
            "metric": "LPM",
            "value": v,
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": conf,
            "interpretation": "LPM_EXTREME_NOISE",
            "flags": ["LPM_EXTREME_NOISE"],
        }

    if v < 20.0:
        return {
            "metric": "LPM",
            "value": v,
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": conf,
            "interpretation": "LPM_EXTREME_LOW",
            "flags": ["LPM_EXTREME_LOW"],
        }

    if v < 40.0:
        score_raw = -3; interp = "BRADY_EXTREME"
        flags.append("LPM_BRADYCARDIA_EXTREME")
    elif v < 60.0:
        score_raw = -2; interp = "BRADY"
        flags.append("LPM_BRADYCARDIA")
    elif v < 100.0:
        score_raw = -1; interp = "NORMAL"
        flags.append("LPM_NORMAL")
    elif v < 150.0:
        score_raw = 0; interp = "SINUS_TACHY_OR_SVT"
        flags.append("LPM_SINUS_TACHY_OR_SVT")
    elif v < 180.0:
        score_raw = +1; interp = "DANGER_ZONE"
        flags.append("LPM_DANGER_ZONE")
    else: > 180.0:
        score_raw = +3; interp = "SUSPICIOUS_VT_VF"
        flags.append("LPM_SUSPICIOUS_VT_VF")

    score_weighted = float(score_raw) * conf

    if conf < 0.3:
        flags.append("LPM_LOW_CONFIDENCE")
    elif conf < 0.6:
        flags.append("LPM_MEDIUM_CONFIDENCE")
    else:
        flags.append("LPM_HIGH_CONFIDENCE")

    return {
        "metric": "LPM",
        "value": v,
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "confidence": conf,
        "interpretation": interp,
        "flags": flags,
    }