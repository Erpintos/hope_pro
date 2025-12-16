from typing import Dict, Any, List
import numpy as np

def table_instability_van_v10(inst_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Tabla Instability (VAN index) -> score (-3..+2) + confidence + flags.
    Filosofía:
      - Ritmo muy estable -> frena (NO_SHOCK)
      - FV típica -> empuja
      - Hiper-variable extremo -> NO suma (artefacto probable)
    Espera (si existen):
      inst_data["van_index"], ["segment_count"], ["mean_segment_amp_mv"], ["is_valid"], ["flags"]
    """
    base_flags: List[str] = list(inst_data.get("flags", []))

    if not bool(inst_data.get("is_valid", False)):
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "confidence": 0.0,
            "van_index": float(inst_data.get("van_index", 0.0) or 0.0),
            "flags": base_flags + ["INST_INVALID"],
            "metric_name": "instability_van_table_v10",
        }

    van = float(inst_data.get("van_index", 0.0) or 0.0)
    seg_count = int(inst_data.get("segment_count", 0) or 0)
    mean_amp = float(inst_data.get("mean_segment_amp_mv", 0.0) or 0.0)

    flags: List[str] = []

    # Score base por VAN
    if van < 0.03:
        score_raw = -3; flags.append("INST_ULTRA_STABLE")
    elif van < 0.08:
        score_raw = -2; flags.append("INST_VERY_STABLE")
    elif van < 0.15:
        score_raw = -1; flags.append("INST_STABLE")
    elif van < 0.30:
        score_raw = 0;  flags.append("INST_MODERATE")
    elif van < 0.50:
        score_raw = +1; flags.append("INST_HIGH")
    elif van < 0.70:
        score_raw = +2; flags.append("INST_VERY_HIGH")
    else:
        score_raw = 0;  flags.append("INST_ARTIFACT_SUSPECTED")  # NUNCA SUMA

    # Confianza (estadística simple)
    confidence = min(1.0, max(0.0, seg_count) * 0.2)  # 5 seg -> 1.0
    if mean_amp < 0.05:
        confidence *= 0.5
        flags.append("INST_LOW_MEAN_AMPLITUDE")

    confidence = float(np.clip(confidence, 0.0, 1.0))
    score_weighted = float(score_raw * confidence)

    return {
        "van_index": float(van),
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "confidence": float(confidence),
        "flags": base_flags + flags,
        "metric_name": "instability_van_table_v10",
    }