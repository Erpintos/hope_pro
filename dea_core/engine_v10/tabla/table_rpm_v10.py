from typing import Dict, Any, List, Tuple
import numpy as np

def _score_rpm_edr_v10(rpm: float, confidence: float) -> Tuple[int, List[str]]:
    """
    SOLO RESTA / VETA.
    Precondición: confidence > 0.40, si no -> neutro.
    """
    if confidence <= 0.40:
        return 0, ["RPM_LOW_CONFIDENCE_IGNORE"]

    if rpm < 6.0:
        return 0, ["RPM_TOO_SLOW"]          # posible PCR real
    if rpm < 10.0:
        return 0, ["RPM_GASPING_ZONE"]      # no vetar
    if rpm <= 25.0:
        return -3, ["RPM_SIGNS_OF_LIFE"]    # veto fuerte
    if rpm <= 35.0:
        return -2, ["RPM_TACHYPNEA"]        # veto medio
    return -1, ["RPM_EXTREME_FAST"]         # veto suave


def table_rpm_edr_v10(edr_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tabla RPM (EDR) -> score + confidence + flags.
    Espera:
      edr_data["rpm"], ["confidence"], ["is_valid"], ["flags"]
    """
    base_flags: List[str] = list(edr_data.get("flags", []))

    if not bool(edr_data.get("is_valid", False)):
        return {
            "rpm": float("nan"),
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": 0.0,
            "flags": base_flags + ["EDR_INVALID"],
            "metric_name": "rpm_edr_table_v10",
        }

    rpm = float(edr_data.get("rpm", 0.0) or 0.0)
    conf = float(edr_data.get("confidence", 0.0) or 0.0)

    if (not np.isfinite(rpm)) or (rpm <= 0):
        return {
            "rpm": float("nan"),
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": float(np.clip(conf, 0.0, 1.0)),
            "flags": base_flags + ["RPM_INVALID_VALUE"],
            "metric_name": "rpm_edr_table_v10",
        }

    conf = float(np.clip(conf, 0.0, 1.0))
    score_raw, flags = _score_rpm_edr_v10(rpm, conf)
    score_weighted = float(score_raw * conf)

    return {
        "rpm": float(rpm),
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "confidence": float(conf),
        "flags": base_flags + flags,
        "metric_name": "rpm_edr_table_v10",
    }