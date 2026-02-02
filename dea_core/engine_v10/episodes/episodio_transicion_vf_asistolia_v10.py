from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'TRANSICION_VF_ASISTOLIA'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        ('blocks_bridged.sqi.score01', 0.35, 0.85, 0.35, 0.95),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio', 0.15, 0.65, 0.15, 0.75),
        ('blocks_raw._base_metrics.sqi.clipping_pct', 0, 0.015, 0, 0.03),
        ('blocks_raw._base_metrics.df_hz.spectral_flatness', 0.15, 0.55, 0.15, 0.65),
        ('blocks_bridged.energia.ene01', 0.15, 0.65, 0.08, 0.65),
        ('blocks_bridged.energia.ene_pct', 0.04, 0.22, 0.02, 0.22),
        ('blocks_bridged.amplitud.val', 0.06, 0.4, 0.04, 0.4),
        ('blocks_raw._base_metrics.amp_ptp_mv', 0.12, 1.2, 0.08, 1.2),
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.2, 0.7, 0.2, 0.8),
        ('blocks_bridged.organizacion.details.org01', 0, 0.3, 0, 0.4),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence', 0.1, 0.55, 0.1, 0.7),
        ('blocks_bridged.organizacion.details.morph_consistency_01', 0, 0.35, 0, 0.45),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max', 0.15, 0.55, 0.15, 0.65),
        ('blocks_bridged.morfologia.details.qrs_confidence_adj', 0.02, 0.35, 0, 0.45),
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
