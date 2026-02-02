from __future__ import annotations
from typing import Any, Dict, List, Tuple
import math

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range, clip01, explain_line

EP_NAME = "INTERFERENCIA_ELECTRICA_PACEMAKER"

CFG = {
    "min_ratio_tol": 0.45,
    "min_hits_tol": 5,
    "rupture_max_rate": 0.20,
    "policy": "VETO_SHOCK",   # ⚠️ veto absoluto

    # (path, central_lo, central_hi, tol_lo, tol_hi, rupture_rule, weight)
    "vars": [
        # -------- GATE --------
        ("blocks_bridged.sqi.score01",                     0.20, 0.85, 0.15, 0.85, None, 0.5),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",       0.25, 0.85, 0.20, 0.85, ("LT", 0.15), 0.6),
        ("blocks_raw._base_metrics.sqi.clipping_pct",      0.00, 0.015, 0.00, 0.030, ("GT", 0.05), 0.8),
        ("blocks_raw._base_metrics.sqi.spectral_flatness", 0.12, 0.45, 0.12, 0.65, ("GT", 0.75), 0.8),

        # -------- ENE --------
        ("blocks_bridged.energia.ene01",                   0.40, 0.95, 0.40, 0.95, ("ENE_CTX", None), 1.2),
        ("blocks_bridged.energia.ene_pct",                 0.05, 0.30, 0.05, 0.40, None, 0.7),

        # -------- AMP --------
        ("blocks_bridged.amplitud.val",                    0.15, 1.50, 0.15, 2.50, ("AMP_RIPPLE", None), 1.0),
        ("blocks_raw._base_metrics.amp_ptp_mv",            0.50, 5.00, 0.50, 8.00, ("AMP_RIPPLE", None), 1.0),

        # -------- RR (NO FIABLE) --------
        ("blocks_bridged.ritmo.lpm",                       0.0, 200.0, 0.0, 200.0, None, 0.3),
        ("blocks_bridged.df_hz.val",                       0.0, math.inf, 0.0, math.inf, ("DF_INTERF", None), 0.9),
        ("blocks_bridged.ritmo.rr_cv",                     0.02, 0.45, 0.0, 1.0, None, 0.3),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",        0.10, 0.85, 0.0, 1.0, None, 0.3),
        ("blocks_bridged.twave.metrics.rr_short_frac",     0.08, 0.45, 0.08, 0.65, ("GT", 0.60), 0.7),

        # -------- ORG (ENGAÑOSO) --------
        ("blocks_bridged.organizacion.details.org01",      0.10, 0.90, 0.10, 0.95, None, 0.4),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",
                                                           0.20, 0.95, 0.20, 0.98, None, 0.4),
        ("blocks_bridged.organizacion.details.morph_consistency_01",
                                                           0.10, 0.95, 0.10, 0.98, None, 0.4),

        # -------- MORFO --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",
                                                           80.0, 200.0, 0.0, math.inf, None, 0.4),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj_01",
                                                           0.20, 0.90, 0.15, 0.90, ("QRS_SPIKE", None), 0.9),
    ],
}

def _rupture_check(v: float, rule, ctx: Dict[str, Any]) -> bool:
    if rule is None:
        return False

    op, thr = rule

    if op == "LT":
        return v < float(thr)

    if op == "GT":
        return v > float(thr)

    # Energía alta no fisiológica + tono dominante
    if op == "ENE_CTX":
        df = get_path(ctx, "blocks_bridged.df_hz.val")
        return (df is not None and (45 <= df <= 65 or 90 <= df <= 130))

    # Ripple de amplitud sin clipping
    if op == "AMP_RIPPLE":
        clip = get_path(ctx, "blocks_raw._base_metrics.sqi.clipping_pct")
        return (clip is not None and clip < 0.02 and v > 2.0)

    # Subarmónicos / tono fijo (50/60 Hz o pacing)
    if op == "DF_INTERF":
        return (45 <= v <= 65) or (90 <= v <= 130)

    # Espigas de marcapasos degradan QRS
    if op == "QRS_SPIKE":
        rr_sf = get_path(ctx, "blocks_bridged.twave.metrics.rr_short_frac")
        return (v < 0.30 and rr_sf is not None and rr_sf > 0.40)

    return False

def evaluate_interferencia_pacemaker_v10(blocks_raw: Dict[str, Any],
                                         blocks_bridged: Dict[str, Any]) -> EpisodeResult:
    ctx = {"blocks_raw": blocks_raw, "blocks_bridged": blocks_bridged}

    var_evals: List[VarEval] = []
    rupture_flags: List[str] = []
    w_sum = w_hits = rupture_w = 0.0
    avail = 0
    explain_lines: List[Tuple[float, str]] = []

    for (path, c_lo, c_hi, t_lo, t_hi, rup_rule, w) in CFG["vars"]:
        v = get_path(ctx, path)
        if v is None:
            var_evals.append(VarEval(path, None, "MISSING", w))
            continue

        avail += 1
        w_sum += w

        if _rupture_check(v, rup_rule, ctx):
            rupture_w += w
            rupture_flags.append(f"CTX:{path}")
            var_evals.append(VarEval(path, v, "INTERF", w))
            explain_lines.append((2.5*w, explain_line(path, v, "INTERF")))
            continue

        if in_range(v, c_lo, c_hi):
            w_hits += w
            var_evals.append(VarEval(path, v, "CENTRAL", w))
        elif in_range(v, t_lo, t_hi):
            w_hits += w
            var_evals.append(VarEval(path, v, "TOL_OK", w))
        else:
            var_evals.append(VarEval(path, v, "OUT", w))

    required_metrics_ok = (avail >= 4)
    match_score = 0.0 if w_sum == 0 else w_hits / w_sum
    rupture_rate = 0.0 if w_sum == 0 else rupture_w / w_sum

    hits = sum(1 for v in var_evals if v.status in ("CENTRAL", "TOL_OK", "INTERF"))
    needed = max(CFG["min_hits_tol"], int(math.ceil(CFG["min_ratio_tol"] * max(avail, 1))))
    passes_majority = hits >= needed

    veto_ok = (required_metrics_ok and passes_majority and rupture_rate <= CFG["rupture_max_rate"])
    policy = CFG["policy"] if veto_ok else "NEUTRAL"

    explain_lines.sort(key=lambda x: x[0], reverse=True)

    return EpisodeResult(
        name=EP_NAME,
        match_score=clip01(match_score),
        policy=policy,
        required_metrics_ok=required_metrics_ok,
        rupture_flags=rupture_flags[:10],
        rupture_rate=clip01(rupture_rate),
        explain=[s for _, s in explain_lines[:3]],
        var_evals=var_evals,
    )
