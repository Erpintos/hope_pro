# ============================================================
# TABLA AXIS V10 (ESTABILIDAD / POLIMORFISMO)
# ============================================================

from typing import Dict, Any


def tabla_axis_v10(
    axis_pattern: str,
    confidence: float
) -> Dict[str, Any]:
    """
    Tabla cerrada de Axis.
    
    Entrada:
        axis_pattern : "STABLE_AXIS" | "ALTERNANS" | "POLYMORPHIC" | "UNDETERMINED"
        confidence   : confianza 0–1 o 0–100

    Salida:
        {
            score_axis: int,
            flags: list[str]
        }
    """

    flags = []

    if confidence is None:
        conf = 0.0
    else:
        conf = float(confidence)
        if conf > 1.0:
            conf /= 100.0

    # --- Tabla base ---
    if axis_pattern == "STABLE_AXIS":
        score = 0
        flags.append("AXIS_STABLE")

    elif axis_pattern == "ALTERNANS":
        score = +1
        flags.append("AXIS_ALTERNANS")

    elif axis_pattern == "POLYMORPHIC":
        score = +2
        flags.append("AXIS_POLYMORPHIC")

    else:
        score = 0
        flags.append("AXIS_UNDETERMINED")

    # --- Modulación por confianza ---
    if conf < 0.5:
        score = 0
        flags.append("AXIS_LOW_CONFIDENCE")
    elif conf < 0.7:
        score = min(score, 1)
        flags.append("AXIS_MEDIUM_CONFIDENCE")

    return {
        "score_axis": int(score),
        "flags": flags,
    }