#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np


def table_sqi_v10(sqi: Optional[float]) -> Dict[str, Any]:
    """
    TABLA SQI V10 (0..1) -> score + nivel
    No decide SHOCK/NO_SHOCK. Solo baremo.

    Rangos:
      <0.30  VERY_LOW   score -5.0
      0.30-0.50 LOW     score -3.0
      0.50-0.70 MID     score -1.0
      0.70-0.90 GOOD    score  0.0
      >0.90  EXCELLENT  score  0.0
    """

    flags: List[str] = []

    if sqi is None or not np.isfinite(float(sqi)):
        return {
            "metric": "SQI",
            "value": 0.0,
            "level": "UNKNOWN",
            "score": 0.0,
            "confidence": 0.0,
            "flags": ["SQI_MISSING"],
        }

    v = float(np.clip(float(sqi), 0.0, 1.0))

    if v < 0.30:
        level, score = "VERY_LOW", -5.0
        flags.append("SQI_VERY_LOW")
    elif v < 0.50:
        level, score = "LOW", -3.0
        flags.append("SQI_LOW")
    elif v < 0.70:
        level, score = "MID", -1.0
        flags.append("SQI_MID")
    elif v <= 0.90:
        level, score = "GOOD", 0.0
        flags.append("SQI_GOOD")
    else:
        level, score = "EXCELLENT", 0.0
        flags.append("SQI_EXCELLENT")

    # Confianza: aquí = SQI mismo (simple y coherente)
    conf = float(v)

    return {
        "metric": "SQI",
        "value": v,
        "level": level,
        "score": float(score),
        "confidence": conf,
        "flags": flags,
    }