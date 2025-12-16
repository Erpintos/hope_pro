from typing import Dict, Any, List
import numpy as np

def table_result(
    value: float,
    score_raw: int,
    confidence: float = 1.0,
    level: str = "UNKNOWN",
    interpretation: str = "",
    flags: List[str] | None = None,
    metric_name: str = "",
) -> Dict[str, Any]:
    """
    Resultado estándar de cualquier tabla clínica V10.
    """

    flags = [] if flags is None else flags

    confidence = float(np.clip(confidence, 0.0, 1.0))
    score_weighted = float(score_raw * confidence)

    return {
        "metric": metric_name,
        "value": float(value) if np.isfinite(value) else 0.0,

        # scoring
        "score_raw": int(score_raw),             # -5 .. +5
        "score_weighted": score_weighted,        # ponderado por confianza

        # contexto
        "level": level,                          # LOW / MID / HIGH / etc
        "confidence": confidence,
        "interpretation": interpretation,
        "flags": flags,

        # control
        "is_positive": score_raw > 0,
        "is_negative": score_raw < 0,
    }