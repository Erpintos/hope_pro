from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'TRANSICION_VF_ASISTOLIA'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # ---------------- GATE (4) ----------------
        ("blocks_bridged.sqi.score01",                         0.30, 0.80, 0.25, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.10, 0.60, 0.08, 0.70),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 2.0, 0.00, 4.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.20, 0.60, 0.18, 0.70),

        # ---------------- ENE (2) ----------------
        ("blocks_bridged.energia.ene01",                       0.08, 0.50, 0.04, 0.60),
        ("blocks_bridged.energia.ene_pct",                     0.025, 0.20, 0.015, 0.25),

        # ---------------- AMP (2) ----------------
        ("blocks_bridged.amplitud.val",                        0.045, 0.35, 0.025, 0.45),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.09,  1.00, 0.05,  1.50),

        # ---------------- RR (5) ----------------
        ("blocks_bridged.ritmo.lpm",                           0.0,  40.0, 0.0,  60.0),
        ("blocks_bridged.df_hz.val",                           0.0,  0.67, 0.0,  1.00),
        ("blocks_bridged.ritmo.rr_cv",                         0.25, 0.75, 0.20, 0.85),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.35, 1.00, 0.25, 1.00),  # añadido (coherente VF→asistolia)
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.25, 0.75, 0.20, 0.85),

        # ---------------- ORG (4) ----------------
        ("blocks_bridged.organizacion.details.org01",          0.00, 0.23, 0.00, 0.33),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.04, 0.48, 0.02, 0.58),
        ("blocks_bridged.organizacion.details.morph_consistency_01",           0.00, 0.28, 0.00, 0.38),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",    0.10, 0.50, 0.05, 0.60),

        # ---------------- MORFO (2) ----------------
        ("blocks_bridged.morfologia.details.qrs_width_ms",      0.0,  80.0, 0.0,  110.0), # añadido (QRS si aparece, estrecho/indefinido)
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",0.01, 0.28, 0.00, 0.38),
    ],
}

def evaluate_transicion_vf_asistolia_v10(
    blocks_raw: Dict[str, Any],
    blocks_bridged: Dict[str, Any],
) -> EpisodeResult:
    ctx = {"blocks_raw": blocks_raw, "blocks_bridged": blocks_bridged}

    var_evals: List[VarEval] = []

    for (path, c_lo, c_hi, t_lo, t_hi) in CFG["vars"]:
        v = get_path(ctx, path)

        if v is None:
            var_evals.append(VarEval(path, None, "MISSING", 1.0))
            continue

        if in_range(v, c_lo, c_hi):
            var_evals.append(VarEval(path, v, "CENTRAL", 1.0))
        elif in_range(v, t_lo, t_hi):
            var_evals.append(VarEval(path, v, "TOL_OK", 1.0))
        else:
            var_evals.append(VarEval(path, v, "OUT", 1.0))

    return EpisodeResult(
        name=EP_NAME,
        match_score=0.0,
        policy=CFG["policy"],
        required_metrics_ok=True,
        rupture_flags=[],
        rupture_rate=0.0,
        explain=[],
        var_evals=var_evals,
    )
