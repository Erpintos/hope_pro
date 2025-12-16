from typing import Dict, Any, List, Tuple
import numpy as np

def _sampen_confidence_v10(sampen_data: Dict[str, Any]) -> Tuple[bool, float, List[str]]:
    """
    Valida SampEn y produce confidence.
    Espera (si existen):
      sampen_data["is_valid"], ["sigma_input_mv"], ["matches_m"], ["flags"]
    """
    flags: List[str] = []
    if not bool(sampen_data.get("is_valid", False)):
        return False, 0.0, ["SAMPEN_MOTOR_INVALID"]

    val = float(sampen_data.get("sampen", 0.0) or 0.0)
    if not np.isfinite(val):
        return False, 0.0, ["SAMPEN_INVALID_VALUE"]

    sigma = float(sampen_data.get("sigma_input_mv", 0.0) or 0.0)
    matches = int(sampen_data.get("matches_m", 0) or 0)
    motor_flags = list(sampen_data.get("flags", []))

    if matches <= 0:
        return False, 0.0, ["SAMPEN_NO_MATCHES"]

    conf = 1.0
    if sigma < 0.05:
        conf *= 0.7
        flags.append("SAMPEN_LOW_AMPLITUDE")
    if matches < 20:
        conf *= 0.5
        flags.append("SAMPEN_FEW_MATCHES")
    if "SAMPEN_CLIPPED_HIGH" in motor_flags:
        conf *= 0.7
        flags.append("SAMPEN_CLIPPED")

    return True, float(np.clip(conf, 0.0, 1.0)), flags


def _score_sampen_v10(sampen: float, confidence: float) -> Tuple[int, List[str]]:
    flags: List[str] = []
    if confidence <= 0.0:
        return 0, ["SAMPEN_CONF_ZERO"]

    if sampen < 0.10:
        return -3, ["SAMPEN_ULTRA_REGULAR"]
    if sampen < 0.60:
        return -2, ["SAMPEN_ORGANIZED"]
    if sampen < 1.00:
        return -1, ["SAMPEN_TRANSITION"]
    if sampen < 1.40:
        return +1, ["SAMPEN_MODERATE_CHAOS"]
    if sampen < 2.20:
        return +2, ["SAMPEN_VF_CHAOS"]
    return 0, ["SAMPEN_EXTREME_RANDOMNESS"]  # artefacto / aleatoriedad


def table_sampen_v10(sampen_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tabla SampEn -> score + confidence + flags.
    """
    base_flags: List[str] = list(sampen_data.get("flags", []))
    ok, conf, val_flags = _sampen_confidence_v10(sampen_data)

    if not ok:
        return {
            "sampen": float("nan"),
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": 0.0,
            "flags": base_flags + val_flags,
            "metric_name": "sampen_table_v10",
        }

    val = float(sampen_data.get("sampen", 0.0) or 0.0)
    score_raw, score_flags = _score_sampen_v10(val, conf)

    # ponderación (sin inventar: simple)
    score_weighted = float(score_raw * conf)

    return {
        "sampen": float(round(val, 3)),
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "confidence": float(conf),
        "flags": base_flags + val_flags + score_flags,
        "metric_name": "sampen_table_v10",
    }