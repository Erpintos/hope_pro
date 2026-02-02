from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "IRREGULAR_BY_ECTOPY_MIX"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD --------
        ("blocks_bridged.sqi.score01", 0.75, 0.95, 0.60, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.60, 0.92, 0.50, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.010, 0.00, 0.020),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.06, 0.24, 0.06, 0.30),

        # -------- ENERGÍA --------
        ("blocks_bridged.energia.ene01", 0.45, 0.88, 0.35, 0.88),
        ("blocks_bridged.energia.ene_pct", 0.12, 0.45, 0.08, 0.45),

        # -------- AMPLITUD --------
        ("blocks_bridged.amplitud.val", 0.20, 1.30, 0.15, 1.30),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.50, 3.20, 0.50, 4.00),

        # -------- RR / FRECUENCIA --------
        ("blocks_bridged.ritmo.lpm", 55.0, 120.0, 45.0, 140.0),
        ("blocks_bridged.df_hz.val", 0.9, 2.0, 0.6, 2.4),
        ("blocks_bridged.organizacion.details.rr_cv", 0.08, 0.22, 0.06, 0.30),
        ("blocks_bridged.organizacion.details.rr_cond_entropy_01", 0.18, 0.50, 0.15, 0.60),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.04, 0.22, 0.04, 0.30),

        # -------- ORGANIZACIÓN --------
        ("blocks_bridged.organizacion.details.org01", 0.45, 0.75, 0.35, 0.85),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.35, 0.75, 0.25, 0.85),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.45, 0.85, 0.35, 0.90),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.45, 0.80, 0.35, 0.90),

        # -------- MORFOLOGÍA --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 80.0, 140.0, 80.0, 170.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.60, 0.90, 0.50, 0.90),
    ],
}


def evaluate_irregular_por_ectopia_mix_v10(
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
