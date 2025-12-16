# ============================================================
# TABLA QRS_WIDTH V10 (MORFOLOGÍA)
# ============================================================

from typing import Optional, Dict, Any
import math


def tabla_qrs_width_v10(
    qrs_width_ms: Optional[float],
    confidence: Optional[float] = None
) -> Dict[str, Any]:
    """
    Tabla cerrada de morfología QRS.
    
    Entrada:
        qrs_width_ms : ancho QRS en ms
        confidence   : confianza 0–1 o 0–100 (opcional)

    Salida:
        {
            score_qrs: int,
            is_ventricular_candidate: bool,
            flags: list[str]
        }
    """

    flags = []

    if qrs_width_ms is None or not math.isfinite(qrs_width_ms) or qrs_width_ms <= 0:
        return {
            "score_qrs": 0,
            "is_ventricular_candidate": False,
            "flags": ["QRS_WIDTH_INVALID"],
        }

    qrs = float(qrs_width_ms)

    # --- Tabla base ---
    if qrs < 80.0:
        score = -3
        is_ventricular = False
        flags.append("QRS_VERY_NARROW")

    elif qrs < 100.0:
        score = -2
        is_ventricular = False
        flags.append("QRS_NARROW")

    elif qrs < 120.0:
        score = 0
        is_ventricular = False
        flags.append("QRS_BORDERLINE")

    elif qrs < 160.0:
        score = +2
        is_ventricular = True
        flags.append("QRS_WIDE")

    else:
        score = +3
        is_ventricular = True
        flags.append("QRS_VERY_WIDE")

    # --- Modulación por confianza (TABLA, no regla clínica) ---
    if confidence is not None and math.isfinite(confidence):
        conf = float(confidence)
        if conf > 1.0:
            conf /= 100.0

        if conf < 0.5:
            score = 0
            flags.append("QRS_LOW_CONFIDENCE")
        elif conf < 0.7:
            score = int(round(score * conf))
            flags.append("QRS_MEDIUM_CONFIDENCE")

    return {
        "score_qrs": int(score),
        "is_ventricular_candidate": bool(is_ventricular),
        "flags": flags,
    }