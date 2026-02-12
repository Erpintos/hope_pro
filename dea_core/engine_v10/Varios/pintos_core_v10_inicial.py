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
        return default
    if not np.isfinite(v):
        return default
    return float(v)


def _conf(res: Dict[str, Any], key: str = "confidence", default: float = 0.0) -> float:
    return _clamp(_f(res.get(key, default), default), 0.0, 100.0)


def _flags_from(res: Dict[str, Any]) -> List[str]:
    for k in ("flags", "resp_flags", "spec_flags", "noise_flags"):
        v = res.get(k)
        if isinstance(v, list):
            return list(v)
    return []


# ------------------------------------------------------------
# BASELINE SCORE opcional (si NO existe score_baseline)
# Tabla que me diste:
# 0.0-0.05 -> 0
# 0.05-0.20 -> -1
# 0.20-0.50 -> -2
# >0.50 -> -3
# ------------------------------------------------------------
def score_baseline_from_wander_mv(baseline_wander_mv: float) -> int:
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
    imp = results.get("impedancia", {})
    noise = results.get("ruido", {})

    score_imp = _f(imp.get("score_impedance", 0.0), 0.0)      # -3..0
    score_noise = _f(noise.get("score_noise", 0.0), 0.0)      # -3..0

    # Baseline opcional desde baseline_wander_mv
    baseline_wander = noise.get("baseline_wander_mv", None)
    score_base = score_baseline_from_wander_mv(baseline_wander) if baseline_wander is not None else 0

    # Veto absoluto si contacto/ruido/baseline están mal
    if score_imp <= -2:
        return True, "VETO_IMPEDANCE"
    if score_noise <= -2:
        return True, "VETO_NOISE"
    if score_base <= -2:
        return True, "VETO_BASELINE"

    # Si algún bloque marca inválido duro
    if imp.get("is_valid") is False:
        return True, "VETO_IMPEDANCE_INVALID"
    if noise.get("is_valid") is False:
        return True, "VETO_NOISE_INVALID"

    return False, ""


def _veto_clinico(results: Dict[str, Any]) -> Tuple[bool, str]:
    tw = results.get("t_wave", {})
    resp = results.get("respiracion", {})

    # T-wave: veto si sospecha y confianza alta
    if bool(tw.get("suspicion_double_count", False)) and _conf(tw) >= 80.0:
        return True, "VETO_TWAVE_DOUBLE_COUNT"

    # Respiración: veto si resp score <= -2 y confianza alta
    score_resp = _f(resp.get("score_resp_rate", 0.0), 0.0)  # negativo = veto
    conf_resp = _f(resp.get("resp_confidence", resp.get("confidence", 0.0)), 0.0)
    if score_resp <= -2 and conf_resp >= 70.0:
        return True, "VETO_EFFECTIVE_BREATHING"

    return False, ""


# ------------------------------------------------------------
# CORE SCORE (0..80 puntos)
# ------------------------------------------------------------
def _core_score_0_80(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    ritmo = results.get("ritmo", {})
    energia = results.get("energia", {})
    org = results.get("organizacion", {})
    caos = results.get("caos", {})

    s_ritmo = _f(ritmo.get("score_ritmo", 0.0), 0.0)            # -3..+3
    s_energy = _f(energia.get("score_energy", 0.0), 0.0)       # -5..+5
    s_org = _f(org.get("organization_score", 0.0), 0.0)        # -3..+3
    s_caos = _f(caos.get("score_caos", 0.0), 0.0)               # -5..+5

    ritmo01 = _clamp((s_ritmo + 3.0) / 6.0, 0.0, 1.0)
    ene01   = _clamp((s_energy + 5.0) / 10.0, 0.0, 1.0)
    org01   = _clamp((s_org + 3.0) / 6.0, 0.0, 1.0)
    caos01  = _clamp((s_caos + 5.0) / 10.0, 0.0, 1.0)

    # Pesos CORE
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
        "s_energy": s_energy, "ene01": ene01,
        "s_org": s_org, "org01": org01,
        "core01": core01,
    }
    return float(pts), dbg

# ------------------------------------------------------------
# AJUSTE MORFOLÓGICO (-20..+20)
# ------------------------------------------------------------
def _adjust_minus20_plus20(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    qrsw = results.get("qrs_width", {})
    morph = results.get("morfologia", {})
    axis = results.get("axis", {})
    amp = results.get("amplitud", {})

    # Aquí asumo que estos bloques te devuelven scores ya tabulados tipo -2..+2 aprox
    s_w  = _f(qrsw.get("score_width", 0.0), 0.0)
    s_m  = _f(morph.get("score_morphology", 0.0), 0.0)
    s_ax = _f(axis.get("score_axis", 0.0), 0.0)
    s_amp = _f(amp.get("score_amp", 0.0), 0.0)

    adj = 0.0
    adj += 8.0 * _clamp(s_w / 2.0, -1.0, 1.0)
    adj += 6.0 * _clamp(s_m / 2.5, -1.0, 1.0)
    adj += 4.0 * _clamp(s_ax / 2.0, -1.0, 1.0)
    adj += 2.0 * _clamp(s_amp / 2.0, -1.0, 1.0)

    adj = _clamp(adj, -20.0, 20.0)
    return float(adj), {"adj": adj, "s_w": s_w, "s_m": s_m, "s_ax": s_ax, "s_amp": s_amp}


def _confidence_global(results: Dict[str, Any]) -> float:
    # Pondera calidad + core
    imp = results.get("impedancia", {})
    noise = results.get("ruido", {})
    ritmo = results.get("ritmo", {})
    energia = results.get("energia", {})
    org = results.get("organizacion", {})

    confs = [
        _conf(imp),
        _conf(noise),
        _conf(ritmo),
        _conf(energia, key="energy_confidence", default=_conf(energia)),
        _conf(org),
    ]
    c = float(np.mean(confs)) if confs else 0.0
    std = float(np.std(confs)) if len(confs) >= 2 else 0.0
    if std > 25.0:
        c *= 0.8
    return float(_clamp(c, 0.0, 100.0))


# ------------------------------------------------------------
# API pública
# ------------------------------------------------------------
def brain_decision_v10(results: Dict[str, Any]) -> Dict[str, Any]:
    out_flags: List[str] = []

    veto0, why0 = _veto_integridad(results)
    if veto0:
        out_flags.append(why0)
        return {
            "decision": "REACQUIRE_SIGNAL",
            "shock_score_0_100": 0.0,
            "confidence": _confidence_global(results),
            "flags": out_flags,
        }

    veto1, why1 = _veto_clinico(results)
    if veto1:
        out_flags.append(why1)
        return {
            "decision": "NO_SHOCK",
            "shock_score_0_100": 0.0,
            "confidence": _confidence_global(results),
            "flags": out_flags,
        }

    core_pts, core_dbg = _core_score_0_80(results)
    adj_pts, adj_dbg = _adjust_minus20_plus20(results)
    score = _clamp(core_pts + adj_pts, 0.0, 100.0)
    conf = _confidence_global(results)

    # Umbrales (para empezar)
    if conf < 50.0:
        decision = "REACQUIRE_SIGNAL"
        out_flags.append("LOW_CONFIDENCE_GLOBAL")
    elif score >= 70.0:
        decision = "SHOCK_ADVISED"
    elif score <= 40.0:
        decision = "NO_SHOCK"
    else:
        decision = "INDETERMINATE"

    return {
        "decision": decision,
        "shock_score_0_100": float(score),
        "confidence": float(conf),
        "flags": out_flags,
        "debug": {"core": core_dbg, "adj": adj_dbg},
    }