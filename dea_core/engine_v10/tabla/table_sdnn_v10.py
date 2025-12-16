#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, Any, List, Optional
import numpy as np

# ------------------------------------------------------------
# SDNN V10: tabla simple + excepción "TRAMPA TV"
#   - SDNN solo ayuda como refuerzo de caos (no decide solo)
#   - Penaliza ritmo metronómico (organizado)
#   - Suma en zona FV (35–70 ms)
#   - Ignora caos excesivo (>70 ms) para evitar FA/artefacto
# ------------------------------------------------------------

def score_sdnn_v10(
    sdnn_ms: float,
    lpm: Optional[float] = None,
    qrs_ms: Optional[float] = None
) -> Dict[str, Any]:
    """
    Devuelve:
      score_sdnn: int (-1,0,+1)
      override_shock: bool (solo para TRAMPA TV)
      flags: List[str]
    """

    flags: List[str] = []

    if sdnn_ms is None or not np.isfinite(sdnn_ms) or sdnn_ms <= 0:
        return {
            "sdnn_ms": float("nan"),
            "score_sdnn": 0,
            "override_shock": False,
            "flags": ["SDNN_INVALID"],
            "is_valid": False,
            "metric_name": "sdnn_table_v10",
        }

    s = float(sdnn_ms)

    # --- Tabla base ---
    if s < 15.0:
        score = -1
        flags.append("SDNN_METRONOMIC")
    elif s < 35.0:
        score = 0
        flags.append("SDNN_NORMAL")
    elif s <= 70.0:
        score = +1
        flags.append("SDNN_VF_ZONE")
    else:
        score = 0
        flags.append("SDNN_TOO_CHAOTIC_IGNORE")

    # --- Excepción vital: TRAMPA TV (override) ---
    override = False
    if score == -1:
        if lpm is not None and qrs_ms is not None:
            if np.isfinite(lpm) and np.isfinite(qrs_ms):
                if float(lpm) > 160.0 and float(qrs_ms) > 120.0:
                    override = True
                    flags.append("SDNN_TRAP_MONO_VT_OVERRIDE")

    return {
        "sdnn_ms": s,
        "score_sdnn": int(score),
        "override_shock": bool(override),
        "flags": flags,
        "is_valid": True,
        "metric_name": "sdnn_table_v10",
    }