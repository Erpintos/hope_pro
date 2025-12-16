#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Dict, Any, List, Optional
import numpy as np


def table_df_hz_v10(
    df_hz: Optional[float],
    df_confidence: Optional[float] = 0.0,
    is_valid_df: bool = True,
    df_rel_power: Optional[float] = None,
    spectral_flatness: Optional[float] = None,
) -> Dict[str, Any]:
    """
    TABLA DF_HZ V10 -> score_raw (-3..+3) y weighted por df_confidence.
    No decide SHOCK/NO_SHOCK. Solo baremo.

    Tabla:
      <1.0      -> -3  (bradicardia/asistolia)
      1.0-2.5   -> -2  (sinusal/taquicardia)
      2.5-3.5   ->  0  (flutter/TV lenta)
      3.5-5.0   -> +2  (TV rápida/VFL)
      5.0-9.0   -> +3  (FV típica / FV+RCP)
      >9.0      -> -3  (ruido HF)

    Requisito mínimo:
      is_valid_df y df_confidence >= 0.4
    """

    flags: List[str] = []

    conf = float(df_confidence) if df_confidence is not None and np.isfinite(float(df_confidence)) else 0.0
    conf = float(np.clip(conf, 0.0, 1.0))

    if (not is_valid_df) or (df_hz is None) or (not np.isfinite(float(df_hz))) or float(df_hz) <= 0 or conf < 0.4:
        return {
            "metric": "DF_HZ",
            "value": 0.0,
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": 0.0,
            "interpretation": "DF_NOT_TRUSTED",
            "flags": ["DF_LOW_CONFIDENCE_OR_INVALID"],
        }

    v = float(df_hz)

    if v < 1.0:
        score_raw = -3; interp = "BRADY_ASYSTOLE"
        flags.append("DF_BRADY_ASYSTOLE")
    elif v < 2.5:
        score_raw = -2; interp = "SINUSAL"
        flags.append("DF_SINUSAL")
    elif v < 3.5:
        score_raw = 0; interp = "GRAY_ZONE"
        flags.append("DF_GRAY_ZONE")
    elif v < 5.0:
        score_raw = +2; interp = "FAST_VT_VFL"
        flags.append("DF_FAST_VT_VFL")
    elif v <= 9.0:
        score_raw = +3; interp = "VF_TYPICAL_OR_RCP"
        flags.append("DF_VF_TYPICAL_OR_RCP")
    else:
        score_raw = -3; interp = "HIGH_FREQ_NOISE"
        flags.append("DF_HIGH_FREQ_NOISE")

    # contexto extra (no cambia score, solo flags)
    if df_rel_power is not None and np.isfinite(float(df_rel_power)):
        rp = float(df_rel_power)
        if rp < 0.2:
            flags.append("DF_LOW_REL_POWER")
        elif rp > 0.4 and 5.0 <= v <= 9.0:
            flags.append("DF_HIGH_POWER_VF_ZONE")

    if spectral_flatness is not None and np.isfinite(float(spectral_flatness)):
        sfm = float(spectral_flatness)
        if sfm > 0.8:
            flags.append("DF_HIGH_FLATNESS")

    if conf < 0.6:
        flags.append("DF_MEDIUM_CONFIDENCE")
    else:
        flags.append("DF_HIGH_CONFIDENCE")

    score_weighted = float(score_raw) * conf

    return {
        "metric": "DF_HZ",
        "value": v,
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "confidence": conf,
        "interpretation": interp,
        "flags": flags,
    }