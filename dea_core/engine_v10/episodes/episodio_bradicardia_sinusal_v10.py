from __future__ import annotations
from typing import Any, Dict, List
from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "BRADICARDIA_SINUSAL"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        ("blocks_bridged.sqi.score01", 0.75, 0.98, 0.6, 0.98),
    ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.6, 0.95, 0.45, 0.95),
    ("blocks_raw._base_metrics.sqi.clipping_pct", 0.0, 0.005, 0.0, 0.015),
    ("blocks_raw._base_metrics.sqi.spectral_flatness", 0.06, 0.2, 0.06, 0.3),
    ("blocks_bridged.energia.ene01", 0.45, 0.85, 0.3, 0.85),
    ("blocks_bridged.energia.ene_pct", 0.12, 0.4, 0.08, 0.4),
    ("blocks_bridged.amplitud.val", 0.2, 1.2, 0.12, 1.2),
    ("blocks_raw._base_metrics.amp_ptp_mv", 0.4, 2.5, 0.25, 2.5),
    ("blocks_bridged.ritmo.lpm", 35.0, 55.0, 30.0, 60.0),
    ("blocks_bridged.df_hz.val", 0.6, 0.95, 0.6, 1.1),
    ("blocks_bridged.ritmo.rr_cv", 0.02, 0.1, 0.02, 0.15),
    ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.08, 0.3, 0.08, 0.45),
    ("blocks_bridged.twave.metrics.rr_short_frac", 0.0, 0.05, 0.0, 0.1),
    ("blocks_bridged.organizacion.details.org01", 0.7, 0.95, 0.55, 0.95),
    ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.6, 0.92, 0.45, 0.92),
    ("blocks_bridged.organizacion.details.morph_consistency_01", 0.75, 0.98, 0.6, 0.98),
    ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.75, 0.98, 0.6, 0.98),
    ("blocks_bridged.morfologia.details.qrs_width_ms", 80.0, 110.0, 80.0, 120.0),
    ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.72, 0.95, 0.55, 0.95),
    ],
}


def evaluate_bradicardia_sinusal_v10(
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

        if c_lo is not None and in_range(v, c_lo, c_hi):
            var_evals.append(VarEval(path, v, "CENTRAL", 1.0))
        elif t_lo is not None and in_range(v, t_lo, t_hi):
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
