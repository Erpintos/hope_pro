#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, Any, List
import numpy as np

# ------------------------------------------------------------
# AMPLITUD (amp_ptp_mv) -> "gate" + score de seguridad
#  Filosofía:
#   - Es una llave dura de calidad física
#   - Fuera de rango => NO_SHOCK (bloquea)
#   - Dentro => neutro (no empuja a shock)
# ------------------------------------------------------------

def score_amplitude_v10(amp_ptp_mv: float) -> Dict[str, Any]:
    flags: List[str] = []

    if amp_ptp_mv is None or not np.isfinite(amp_ptp_mv):
        return {
            "amp_ptp_mv": float("nan"),
            "pass_to_brain": False,
            "score_amp": -3,
            "decision_hint": "NO_SHOCK",
            "flags": ["AMP_INVALID"],
            "is_valid": False,
            "metric_name": "amplitude_table_v10",
        }

    a = float(amp_ptp_mv)

    # <0.10 mV -> demasiado bajo (asistolia/ruido de fondo)
    if a < 0.10:
        flags.append("AMP_TOO_LOW_ASYSTOLE")
        return {
            "amp_ptp_mv": a,
            "pass_to_brain": False,
            "score_amp": -3,
            "decision_hint": "NO_SHOCK",
            "flags": flags,
            "is_valid": True,
            "metric_name": "amplitude_table_v10",
        }

    # >2.50 mV -> probable artefacto/golpe/saturación
    if a > 2.50:
        flags.append("AMP_TOO_HIGH_ARTIFACT")
        return {
            "amp_ptp_mv": a,
            "pass_to_brain": False,
            "score_amp": -3,
            "decision_hint": "NO_SHOCK",
            "flags": flags,
            "is_valid": True,
            "metric_name": "amplitude_table_v10",
        }

    # zona válida -> pasa, pero NO suma
    flags.append("AMP_OK_FOR_ANALYSIS")
    return {
        "amp_ptp_mv": a,
        "pass_to_brain": True,
        "score_amp": 0,
        "decision_hint": "PASS",
        "flags": flags,
        "is_valid": True,
        "metric_name": "amplitude_table_v10",
    }