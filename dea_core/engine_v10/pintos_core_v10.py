# dea_core/engine_v10/pintos_core_v10.py
from __future__ import annotations

from typing import Dict, Any, List, Tuple
import numpy as np


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if not np.isfinite(v):
        return float(default)
    return float(v)


def _conf(res: Dict[str, Any], key: str = "confidence", default: float = 0.0) -> float:
    return _clamp(_f(res.get(key, default), default), 0.0, 100.0)


def score_baseline_from_wander_mv(baseline_wander_mv: float) -> int:
    """
    0.0-0.05 -> 0
    0.05-0.20 -> -1
    0.20-0.50 -> -2
    >0.50 -> -3
    """
    v = _f(baseline_wander_mv, 0.0)
    if v <= 0.05:
        return 0
    if v <= 0.20:
        return -1
    if v <= 0.50:
        return -2
    return -3


# ------------------------------------------------------------
# VETOS
# ------------------------------------------------------------
def _veto_integridad(results: Dict[str, Any]) -> Tuple[bool, str]:
    imp = results.get("impedancia", {}) or {}
    noise = results.get("ruido", {}) or {}

    score_imp = _f(imp.get("score_impedance", 0.0), 0.0)   # típicamente -3..0 (veto)
    score_noise = _f(noise.get("score_noise", 0.0), 0.0)   # típicamente -3..0

    baseline_wander = noise.get("baseline_wander_mv", None)
    score_base = score_baseline_from_wander_mv(baseline_wander) if baseline_wander is not None else 0

    # Vetos duros (integridad de señal)
    if score_imp <= -2:
        return True, "VETO_IMPEDANCE"
    if score_noise <= -2:
        return True, "VETO_NOISE"
    if score_base <= -2:
        return True, "VETO_BASELINE"

    if imp.get("is_valid") is False:
        return True, "VETO_IMPEDANCE_INVALID"
    if noise.get("is_valid") is False:
        return True, "VETO_NOISE_INVALID"

    return False, ""


def _veto_clinico(results: Dict[str, Any]) -> Tuple[bool, str]:
    # OJO: en tu test la key es "twave" (no "t_wave")
    tw = results.get("twave", {}) or {}
    resp = results.get("respiracion", {}) or {}

    # T-wave: veto si sospecha y confianza alta
    if bool(tw.get("suspicion_double_count", False)) and _conf(tw) >= 80.0:
        return True, "VETO_TWAVE_DOUBLE_COUNT"

    # Respiración: veto si score <= -2 y confianza alta
    score_resp = _f(resp.get("score_resp_rate", 0.0), 0.0)
    conf_resp = _f(resp.get("resp_confidence", resp.get("confidence", 0.0)), 0.0)
    if score_resp <= -2 and conf_resp >= 70.0:
        return True, "VETO_EFFECTIVE_BREATHING"

    return False, ""


# ------------------------------------------------------------
# CORE SCORE (0..80 puntos)
#  - TODO en -3..+3 (ritmo, energía, org, caos)
# ------------------------------------------------------------
def _core_score_0_80(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    ritmo = results.get("ritmo", {}) or {}
    energia = results.get("energia", {}) or {}
    org = results.get("organizacion", {}) or {}
    caos = results.get("caos", {}) or {}

    # Scores esperados (objetivo): -3..+3
    s_ritmo = _f(ritmo.get("score_ritmo", 0.0), 0.0)

    # energía: tu bloque a veces puede ir fuera; lo recortamos a -3..+3
    s_energy_raw = _f(energia.get("score_energy", 0.0), 0.0)
    s_energy = _clamp(s_energy_raw, -3.0, 3.0)

    s_org = _f(org.get("organization_score", 0.0), 0.0)

    # caos: debe ser -3..+3 (tu nuevo bloque de caos debe dar esto)
    s_caos_raw = _f(caos.get("score_caos", 0.0), 0.0)
    s_caos = _clamp(s_caos_raw, -3.0, 3.0)

    ritmo01 = _clamp((s_ritmo + 3.0) / 6.0, 0.0, 1.0)
    ene01   = _clamp((s_energy + 3.0) / 6.0, 0.0, 1.0)
    org01   = _clamp((s_org + 3.0) / 6.0, 0.0, 1.0)
    caos01  = _clamp((s_caos + 3.0) / 6.0, 0.0, 1.0)

    # Pesos CORE (ajustables)
    w_caos  = 0.35
    w_ritmo = 0.25
    w_ene   = 0.20
    w_org   = 0.20

    core01 = (
        w_caos  * caos01 +
        w_ritmo * ritmo01 +
        w_ene   * ene01 +
        w_org   * org01
    )

    pts = 80.0 * core01

    dbg = {
        "s_caos": s_caos, "caos01": caos01,
        "s_ritmo": s_ritmo, "ritmo01": ritmo01,
        "s_energy_raw": s_energy_raw, "s_energy": s_energy, "ene01": ene01,
        "s_org": s_org, "org01": org01,
        "core01": core01,
    }
    return float(pts), dbg


# ------------------------------------------------------------
# AJUSTE MORFOLÓGICO (-20..+20)
#  - SOLO usamos lo que realmente tienes hoy:
#    qrs_width, morfologia, amplitud (axis si existe)
# ------------------------------------------------------------
def _adjust_minus20_plus20(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    qrsw = results.get("qrs_width", {}) or {}
    morph = results.get("morfologia", {}) or {}
    amp = results.get("amplitud", {}) or {}
    axis = results.get("axis", {}) or {}

    # QRS width: en tu integración tú guardaste "score_qrs_width"
    s_w = _f(qrsw.get("score_qrs_width", qrsw.get("score_width", 0.0)), 0.0)

    # Morfología/amplitud/eje: si no existen aún, quedan 0
    s_m  = _f(morph.get("score_morphology", 0.0), 0.0)
    s_amp = _f(amp.get("score_amp", 0.0), 0.0)
    s_ax = _f(axis.get("score_axis", 0.0), 0.0)

    adj = 0.0
    adj += 8.0 * _clamp(s_w / 3.0, -1.0, 1.0)
    adj += 6.0 * _clamp(s_m / 3.0, -1.0, 1.0)
    adj += 4.0 * _clamp(s_ax / 3.0, -1.0, 1.0)
    adj += 2.0 * _clamp(s_amp / 3.0, -1.0, 1.0)

    adj = _clamp(adj, -20.0, 20.0)
    return float(adj), {"adj": adj, "s_w": s_w, "s_m": s_m, "s_ax": s_ax, "s_amp": s_amp}


def _confidence_global(results: Dict[str, Any]) -> float:
    imp = results.get("impedancia", {}) or {}
    noise = results.get("ruido", {}) or {}
    ritmo = results.get("ritmo", {}) or {}
    energia = results.get("energia", {}) or {}
    org = results.get("organizacion", {}) or {}

    confs = [
        _conf(imp),
        _conf(noise),
        _conf(ritmo),
        _conf(energia, key="confidence", default=_conf(energia)),
        _conf(org),
    ]
    c = float(np.mean(confs)) if confs else 0.0
    std = float(np.std(confs)) if len(confs) >= 2 else 0.0
    if std > 