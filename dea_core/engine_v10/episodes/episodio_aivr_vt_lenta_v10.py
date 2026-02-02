from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'AIVR_OR_SLOW_VT'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        ('blocks_bridged.sqi.score01', 0.7, 0.95, 0.55, 0.95),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio', 0.55, 0.9, 0.45, 0.9),
        ('blocks_raw._base_metrics.sqi.clipping_pct', 0, 0.012, 0, 0.025),
        ('blocks_raw._base_metrics.df_hz.spectral_flatness', 0.06, 0.22, 0.06, 0.28),
        ('blocks_bridged.energia.ene01', 0.45, 0.9, 0.35, 0.9),
        ('blocks_bridged.energia.ene_pct', 0.12, 0.45, 0.08, 0.45),
        ('blocks_bridged.amplitud.val', 0.2, 1.5, 0.15, 1.5),
        ('blocks_raw._base_metrics.amp_ptp_mv', 0.5, 3.5, 0.5, 4.5),
        ('blocks_bridged.ritmo.lpm', 60, 110, 50, 130),
        ('blocks_bridged.df_hz.val', 1, 1.8, 1, 2.2),
        ('blocks_bridged.organizacion.details.rr_cv', 0.01, 0.08, 0.01, 0.12),
        ('blocks_bridged.organizacion.details.rr_cond_entropy_01', 0.05, 0.25, 0.05, 0.35),
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.01, 0.1, 0.01, 0.15),
        ('blocks_bridged.organizacion.details.org01', 0.65, 0.92, 0.55, 0.92),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence', 0.6, 0.92, 0.5, 0.92),
        ('blocks_bridged.organizacion.details.morph_consistency_01', 0.6, 0.95, 0.5, 0.95),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max', 0.6, 0.92, 0.5, 0.92),
        ('blocks_bridged.morfologia.details.qrs_width_ms', 130, 220, 130, 240),
        ('blocks_bridged.morfologia.details.qrs_confidence_adj', 0.6, 0.92, 0.5, 0.92),
    ],
}


def evaluate_aivr_vt_lenta_v10(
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
