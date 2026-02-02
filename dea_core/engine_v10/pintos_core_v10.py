# dea_core/engine_v10/pintos_core_v10.py
from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np

from dea_core.engine_v10.pintos_bridge_v10 import normalize_results_for_core_v10


# ============================================================
# Helpers
# ============================================================
def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))

def _clamp01(x: float) -> float:
    return _clamp(float(x), 0.0, 1.0)

def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if not np.isfinite(v):
        return float(default)
    return float(v)

def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}

def _conf(res: Dict[str, Any], key: str = "confidence", default: float = 0.0) -> float:
    # Conf siempre se trata como 0..100; tolera 0..1.
    v = _f(res.get(key, default), default)
    if v <= 1.5:
        v *= 100.0
    return _clamp(v, 0.0, 100.0)


# ============================================================
# Vetos (core)
# NOTE: Vetos eliminados en esta variante. El gating se gestiona fuera del core.
# ============================================================



# ============================================================
# CORE SCORE (0..80) basado en score01 (instantáneo, stateless)
# ============================================================
def _core_score_0_80(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    ritmo = _as_dict(results.get("ritmo"))
    energia = _as_dict(results.get("energia"))
    org = _as_dict(results.get("organizacion"))
    caos = _as_dict(results.get("caos"))

    # score01 canónicos (0..1)
    ritmo01 = _clamp01(_f(ritmo.get("ritmo01", ritmo.get("score01", 0.0)), 0.0))
    ene01 = _clamp01(_f(energia.get("ene01", energia.get("score01", energia.get("score_energy", 0.0))), 0.0))
    coh01 = _clamp01(_f(org.get("coh01", org.get("score01", 0.0)), 0.0))
    caos01 = _clamp01(_f(caos.get("caos01", caos.get("score01", caos.get("instability", 0.0))), 0.0))

    # Pesos (80 pts max)
    w_caos = 0.35
    w_ritmo = 0.25
    w_ene = 0.20
    w_coh = 0.20

    core01 = (w_caos * caos01) + (w_ritmo * ritmo01) + (w_ene * ene01) + (w_coh * coh01)
    pts = 80.0 * _clamp01(core01)

    dbg = {
        "caos01": float(caos01),
        "ritmo01": float(ritmo01),
        "ene01": float(ene01),
        "coh01": float(coh01),
        "core01": float(core01)
    }
    return float(pts), dbg


# ============================================================
# Ajuste morfológico (-20..+20)
# (hoy neutro; queda para extender más adelante)
# ============================================================
def _adjust_minus20_plus20(results: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    adj = 0.0
    return float(adj), {"adj": float(adj)}


# ============================================================
# Confidence global 0..100
# ============================================================
def _confidence_global_0_100(results: Dict[str, Any]) -> float:
    imp = _as_dict(results.get("impedancia"))
    noise = _as_dict(results.get("ruido"))
    ritmo = _as_dict(results.get("ritmo"))
    energia = _as_dict(results.get("energia"))
    org = _as_dict(results.get("organizacion"))
    sqi = _as_dict(results.get("sqi"))

    confs = [
        _conf(imp),
        _conf(noise),
        _conf(ritmo),
        _conf(energia),
        _conf(org),
        _conf(sqi),
    ]
    c = float(np.mean(confs)) if confs else 0.0
    std = float(np.std(confs)) if len(confs) >= 2 else 0.0

    if std > 20.0:
        c *= 0.85

    return _clamp(c, 0.0, 100.0)


def pintos_core_v10(bridged: Dict[str, Any], brain_raw: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """
    Entrada:
      - bridged: output del bridge (contrato canónico).
      - brain_raw: state dict (se reutiliza entre ventanas). Si viene None => se crea.

    Salida (campos clave):
      - phys_evidence_01: físico instantáneo (0..1), basado en score01
      - phys_trust_01: memoria/histeresis (0..1) para persistencia de FV
      - phys_01: mezcla final (0..1) = max(phys_evidence_01, W_NOW*evidence + W_MEM*trust)
      - phys_pts: puntos 0..100 (instantáneo + adj)
      - phys_reason: OK o motivo si cae a 0 por veto
      - confidence_global: 0..100
    """
    d = bridged if isinstance(bridged, dict) else {}
    meta = _as_dict(d.get("_metadata"))
    if not (isinstance(meta.get("bridge_version", ""), str) and "V10" in meta.get("bridge_version", "")):
        raise ValueError(
            "pintos_core_v10 expects bridged input from normalize_results_for_core_v10 "
            "(missing _metadata.bridge_version)"
        )

    # Estado (se pasa de ventana en ventana)
    state: Dict[str, Any] = brain_raw if isinstance(brain_raw, dict) else {}
    results = d

    # Vetos (core) eliminados: el gating se gestiona fuera del core

    # Instantáneo (0..100 pts)
    core_pts, core_dbg = _core_score_0_80(results)
    adj, adj_dbg = _adjust_minus20_plus20(results)

    phys_pts = _clamp(core_pts + adj, 0.0, 100.0)
    phys_evidence_01 = _clamp01(phys_pts / 100.0)

    
    # ------------------------------------------------------------
    # TRUST / memoria FV DESHABILITADOS (2026-01): sin histeresis,
    # sin mezcla con memoria, sin gating por SQI aquí.
    # La evidencia física final es la instantánea.
    # ------------------------------------------------------------
    phys_mem_mix_01 = phys_evidence_01

    return {
        **state,
        "phys_evidence_01": float(phys_evidence_01),
        "phys_mem_mix_01": float(phys_mem_mix_01),
        "phys_pts": float(phys_pts),
        "phys_reason": "OK",
        "confidence_global": float(_confidence_global_0_100(results)),
        "debug": {
            **core_dbg,
            **adj_dbg,
            "core_pts": float(core_pts),
            "adj_pts": float(adj),
            "phys_pts": float(phys_pts),
            "phys_evidence_01": float(phys_evidence_01),
            "phys_mem_mix_01": float(phys_mem_mix_01)
}
    }


def pintos_core_v10_legacy(bridged_or_raw: Dict[str, Any], brain_raw: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Wrapper backwards-compatible: si entra raw, lo normaliza vía bridge."""
    d = bridged_or_raw if isinstance(bridged_or_raw, dict) else {}
    meta = _as_dict(d.get("_metadata"))
    if isinstance(meta.get("bridge_version", ""), str) and "V10" in meta.get("bridge_version", ""):
        return pintos_core_v10(d, brain_raw=brain_raw)

    bridged = normalize_results_for_core_v10(d)
    return pintos_core_v10(bridged, brain_raw=brain_raw)
