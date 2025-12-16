# ============================================================
# BLOQUE MORFOLOGÍA V10.1  (QRS_WIDTH + AXIS)  - ROBUSTO
#   - NO calcula métricas
#   - NO aplica tablas (scores ya vienen tabulados fuera)
#   - SOLO fusiona scores + confianza + flags clínicos
# ============================================================

from typing import Optional, Dict, Any, List
import math


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _to_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _to_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _to_0_1(conf: Any) -> float:
    """Admite 0..1 o 0..100."""
    v = _to_float(conf, default=0.0)
    v = 0.0 if v is None else v
    return _clamp(v / 100.0) if v > 1.0 else _clamp(v)


def morfologia_invalida(reason: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "score_morphology": 0.0,
        "confidence": 0.0,
        "is_ventricular_candidate": False,
        "flags": [f"MORPH_INVALID_{reason}"],
        "details": details or {},
        "clinical_interpretation": f"Morfología inválida: {reason}.",
    }


def calcular_confianza_global(q_conf: float, a_conf: float) -> float:
    """
    Confianza global:
      - media ponderada (60% QRS, 40% Axis)
      - penalización suave si alguno < 0.30
    """
    q = _clamp(_to_0_1(q_conf))
    a = _clamp(_to_0_1(a_conf))

    conf_base = 0.6 * q + 0.4 * a

    penalty = 1.0
    if q < 0.30:
        penalty *= (q / 0.30)
    if a < 0.30:
        penalty *= (a / 0.30)

    return _clamp(conf_base * penalty)


def aplicar_confianza_continua(score: float, conf: float) -> float:
    """
    Confianza continua:
      - conf <= 0.2  -> 0
      - conf >= 0.8  -> score completo
      - entre medias -> transición suave
    """
    c = _clamp(conf)
    if c <= 0.2:
        return 0.0
    if c >= 0.8:
        return float(score)

    t = (c - 0.2) / 0.6  # 0..1
    factor = 1.0 / (1.0 + math.exp(-10.0 * (t - 0.5)))
    return float(score) * float(factor)


def ajustar_confianza_por_amplitud(
    qrs_conf: float,
    amplitude_mv_ptp: Optional[float],
    threshold: float = 0.15
) -> float:
    """
    Reduce confianza si amplitud es muy baja (sanidad).
    """
    c = _clamp(qrs_conf)

    if amplitude_mv_ptp is None:
        return c

    amp = _to_float(amplitude_mv_ptp, default=None)
    if amp is None or amp <= 0.0:
        return 0.0

    if amp < threshold:
        reduction = _clamp(amp / threshold)         # 0..1
        return _clamp(c * (0.2 + 0.8 * reduction))  # suave, no “corte”

    return c


def detectar_patron_tv_monomorfa(
    qrs_width_ms: float,
    qrs_conf: float,
    axis_pattern: str,
    axis_conf: float
) -> bool:
    """Marca patrón compatible con TV monomorfa (NO decide)."""
    return (
        qrs_width_ms >= 120.0 and
        qrs_conf >= 0.6 and
        axis_pattern in ("STABLE_AXIS", "ALTERNANS") and
        axis_conf >= 0.5
    )


def necesita_override_tv_monomorfa(morfologia: Dict[str, Any], lpm: float) -> bool:
    """
    Helper para el cerebro (fuera del bloque):
    si morfología sugiere TV monomorfa y LPM es extrema -> considerar override.
    """
    l = _to_float(lpm, default=0.0) or 0.0
    flags = morfologia.get("flags", []) or []
    return ("PATTERN_MONOMORPHIC_VT" in flags) and (l > 160.0)


def bloque_morfologia_from_blocks(
    qrs_res: Dict[str, Any],
    axis_res: Dict[str, Any],
    amp_res: Optional[Dict[str, Any]] = None,
    pesos_score: Optional[Dict[str, float]] = None,  # default 70/30
) -> Dict[str, Any]:
    """
    BLOQUE MORFOLOGÍA V10.1

    - Inputs: salidas de bloques ya hechos (QRS_WIDTH, AXIS, opcional AMP)
    - Output: score morfología + confianza + flags
    """
    flags: List[str] = []

    # -----------------------------
    # 1) Validaciones mínimas de input
    # -----------------------------
    if not isinstance(qrs_res, dict):
        return morfologia_invalida("QRS_RES_NOT_DICT")
    if not isinstance(axis_res, dict):
        return morfologia_invalida("AXIS_RES_NOT_DICT")

    if "qrs_width_ms" not in qrs_res:
        return morfologia_invalida("QRS_WIDTH_MISSING", {"keys_qrs": list(qrs_res.keys())})
    if "confidence" not in qrs_res:
        return morfologia_invalida("QRS_CONF_MISSING", {"keys_qrs": list(qrs_res.keys())})

    if "axis_pattern" not in axis_res:
        return morfologia_invalida("AXIS_PATTERN_MISSING", {"keys_axis": list(axis_res.keys())})
    if "confidence" not in axis_res:
        return morfologia_invalida("AXIS_CONF_MISSING", {"keys_axis": list(axis_res.keys())})

    # -----------------------------
    # 2) Extraer QRS / AXIS
    # -----------------------------
    qrs_width_ms = _to_float(qrs_res.get("qrs_width_ms"), default=0.0) or 0.0
    qrs_score_in = _to_float(qrs_res.get("score_width", 0.0), default=0.0) or 0.0
    qrs_conf = _to_0_1(qrs_res.get("confidence", 0.0))
    qrs_class = str(qrs_res.get("classification", "UNCERTAIN"))

    axis_score_in = _to_float(axis_res.get("score_axis", 0.0), default=0.0) or 0.0
    axis_conf = _to_0_1(axis_res.get("confidence", 0.0))
    axis_pattern = str(axis_res.get("axis_pattern", "UNDETERMINED"))

    # -----------------------------
    # 3) Ajuste por amplitud (solo confianza QRS)
    # -----------------------------
    amp_mv = None
    if isinstance(amp_res, dict):
        amp_mv = (
            amp_res.get("amp_ptp_mv")
            or amp_res.get("amplitude_mv_ptp")
            or amp_res.get("ptp_mv")
        )
        amp_mv = _to_float(amp_mv, default=None)

    qrs_conf_adj = ajustar_confianza_por_amplitud(qrs_conf, amp_mv, threshold=0.15)
    if amp_mv is not None and amp_mv < 0.15:
        flags.append("MORPH_LOW_AMPLITUDE_WARNING")

    # -----------------------------
    # 4) Pesos score (70/30 por defecto)
    # -----------------------------
    if pesos_score is None:
        pesos_score = {"qrs": 0.70, "axis": 0.30}
    total = float((pesos_score.get("qrs", 0.70) or 0.0) + (pesos_score.get("axis", 0.30) or 0.0))
    wq = float(pesos_score.get("qrs", 0.70)) / total if total > 0 else 0.70
    wa = float(pesos_score.get("axis", 0.30)) / total if total > 0 else 0.30

    # -----------------------------
    # 5) Confianza global + score continuo
    # -----------------------------
    conf_global = calcular_confianza_global(qrs_conf_adj, axis_conf)

    qrs_score_eff = aplicar_confianza_continua(qrs_score_in, qrs_conf_adj)
    axis_score_eff = aplicar_confianza_continua(axis_score_in, axis_conf)

    raw_score = (wq * qrs_score_eff) + (wa * axis_score_eff)

    if conf_global <= 0.2:
        score_morph = 0.0
        flags.append("MORPH_LOW_CONFIDENCE_IGNORE")
    else:
        score_morph = raw_score * conf_global
        if conf_global < 0.6:
            flags.append("MORPH_MODERATE_CONFIDENCE")

    # -----------------------------
    # 6) Flags clínicos (no deciden)
    # -----------------------------
    is_ventricular_candidate = bool(qrs_width_ms >= 120.0 and qrs_conf_adj >= 0.6 and qrs_score_eff > 0.0)
    if is_ventricular_candidate:
        flags.append("MORPH_VENTRICULAR_CANDIDATE")

    if axis_pattern == "POLYMORPHIC" and axis_conf >= 0.7:
        flags.append("MORPH_POLYMORPHIC_PATTERN")

    if axis_pattern == "ALTERNANS" and axis_conf >= 0.7:
        flags.append("MORPH_ALTERNANS_PATTERN")

    if detectar_patron_tv_monomorfa(qrs_width_ms, qrs_conf_adj, axis_pattern, axis_conf):
        flags.append("PATTERN_MONOMORPHIC_VT")

    # -----------------------------
    # 7) Clamp final (más clínico / conservador)
    # -----------------------------
    score_morph = float(max(-2.0, min(score_morph, 2.0)))

    # -----------------------------
    # 8) Interpretación más rica
    # -----------------------------
    interpretation = (
        f"Morfología (QRS={qrs_class}, Axis={axis_pattern}). "
        f"Score={score_morph:.2f}, conf={conf_global*100:.0f}%."
    )
    if "PATTERN_MONOMORPHIC_VT" in flags:
        interpretation += " Patrón compatible con TV monomorfa."
    if "MORPH_VENTRICULAR_CANDIDATE" in flags:
        interpretation += " Origen ventricular probable."
    if "MORPH_POLYMORPHIC_PATTERN" in flags:
        interpretation += " Patrón polimórfico (TVP/Torsades) posible."
    if "MORPH_ALTERNANS_PATTERN" in flags:
        interpretation += " Alternancia eléctrica detectada."
    if "MORPH_LOW_AMPLITUDE_WARNING" in flags:
        interpretation += " Amplitud baja: confianza QRS reducida."

    return {
        "score_morphology": score_morph,
        "confidence": float(conf_global * 100.0),  # 0–100
        "is_ventricular_candidate": is_ventricular_candidate,
        "flags": flags,
        "details": {
            "qrs_width_ms": qrs_width_ms,
            "qrs_score_in": float(qrs_score_in),
            "qrs_score_eff": float(qrs_score_eff),
            "qrs_confidence_in": float(qrs_conf * 100.0),
            "qrs_confidence_adj": float(qrs_conf_adj * 100.0),
            "axis_pattern": axis_pattern,
            "axis_score_in": float(axis_score_in),
            "axis_score_eff": float(axis_score_eff),
            "axis_confidence": float(axis_conf * 100.0),
            "weights_score": {"qrs": float(wq), "axis": float(wa)},
            "raw_score": float(raw_score),
            "amp_mv_ptp": amp_mv,
        },
        "clinical_interpretation": interpretation,
    }