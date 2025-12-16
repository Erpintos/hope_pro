#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, Any, List, Optional, Tuple
import numpy as np

# ------------------------------------------------------------
# SPEC_POWER 4–10% -> score
#  Filosofía:
#   - Sí puede empujar (porque es evidencia espectral de FV)
#   - Pero >90% se trata como caso especial (paradoja espectral)
# ------------------------------------------------------------

def _score_spec_power_high_case(
    sp: float,
    df_hz: Optional[float],
    sqi: Optional[float],
    amp_ptp: Optional[float],
) -> Tuple[int, List[str]]:
    flags: List[str] = ["SPEC_EXTREME_CONCENTRATION"]

    # DF muy alta -> ruido/RCP
    if df_hz is not None and np.isfinite(df_hz) and float(df_hz) > 10.0:
        flags.append("SPEC_VETO_HIGH_FREQ_NOISE")
        return -2, flags

    # SQI mala -> no fiable
    if sqi is not None and np.isfinite(sqi) and float(sqi) < 0.6:
        flags.append("SPEC_IGNORE_BAD_SQI")
        return 0, flags

    # amplitud baja -> fondo/ruido
    if amp_ptp is not None and np.isfinite(amp_ptp) and float(amp_ptp) < 0.2:
        flags.append("SPEC_IGNORE_LOW_AMP")
        return 0, flags

    # DF baja con potencia altísima -> raro, empuje suave
    if df_hz is not None and np.isfinite(df_hz) and float(df_hz) < 3.0:
        flags.append("SPEC_WEIRD_LOW_DF_HIGH_POWER")
        return +1, flags

    # Caso “limpio” FV intensa
    if (
        df_hz is not None and np.isfinite(df_hz) and 3.5 <= float(df_hz) <= 8.0 and
        sqi is not None and np.isfinite(sqi) and float(sqi) > 0.8 and
        amp_ptp is not None and np.isfinite(amp_ptp) and float(amp_ptp) > 0.5
    ):
        flags.append("SPEC_PURE_VF")
        return +3, flags

    flags.append("SPEC_SUSPICIOUS_HIGH_POWER_NEEDS_CONTEXT")
    return +1, flags


def score_spec_power_v10(
    spec_power_4_10: float,
    df_hz: Optional[float] = None,
    sqi: Optional[float] = None,
    amp_ptp: Optional[float] = None,
) -> Dict[str, Any]:
    flags: List[str] = []

    if spec_power_4_10 is None or not np.isfinite(spec_power_4_10):
        return {
            "spec_power_4_10": float("nan"),
            "score_spec_power": 0,
            "flags": ["SPEC_MISSING"],
            "is_valid": False,
            "metric_name": "spec_power_table_v10",
        }

    sp = float(np.clip(float(spec_power_4_10), 0.0, 100.0))

    # <2% casi nada de energía FV
    if sp < 2.0:
        flags.append("SPEC_ALMOST_NO_FV_POWER")
        return {
            "spec_power_4_10": sp,
            "score_spec_power": -3,
            "flags": flags,
            "is_valid": True,
            "metric_name": "spec_power_table_v10",
        }

    # >90% caso especial
    if sp > 90.0:
        score, f2 = _score_spec_power_high_case(sp, df_hz, sqi, amp_ptp)
        return {
            "spec_power_4_10": sp,
            "score_spec_power": int(score),
            "flags": f2,
            "is_valid": True,
            "metric_name": "spec_power_table_v10",
        }

    # Tabla base 2–90
    if sp < 10.0:
        flags.append("VERY_LOW_FV_POWER")
        score = -2
    elif sp < 25.0:
        flags.append("LOW_FV_POWER_ORG_RHYTHM")
        score = -1
    elif sp < 45.0:
        flags.append("MID_FV_POWER_GRAY_ZONE")
        score = 0
    elif sp < 65.0:
        flags.append("HIGH_FV_POWER_POSSIBLE_SHOCK")
        score = +1
    elif sp < 80.0:
        flags.append("VERY_HIGH_FV_POWER_LIKELY_VF")
        score = +2
    else:
        flags.append("EXTREME_FV_POWER_CHECK_CONTEXT")
        score = +3

    return {
        "spec_power_4_10": sp,
        "score_spec_power": int(score),
        "flags": flags,
        "is_valid": True,
        "metric_name": "spec_power_table_v10",
    }