from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "TORSADES_POSSIBLE"

CFG: Dict[str, Any] = {
    "policy": 'ALLOW_SHOCK',
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        ("blocks_bridged.sqi.score01", 0.50, 0.85, 0.40, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.35, 0.80, 0.25, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 2.0, 0.00, 3.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.12, 0.40, 0.10, 0.55),

        # -------- ENERGÍA (2 Hits) --------
        ("blocks_bridged.energia.ene01", 0.40, 0.85, 0.30, 0.90),
        ("blocks_bridged.energia.ene_pct", 0.08, 0.38, 0.05, 0.45),

        # -------- AMPLITUD (2 Hits) --------
        ("blocks_bridged.amplitud.val", 0.15, 1.40, 0.10, 1.60),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.40, 4.50, 0.30, 5.50),

        # -------- RR / DINÁMICA (5 Hits) --------
        ("blocks_bridged.ritmo.lpm", 150.0, 250.0, 130.0, 300.0),
        ("blocks_bridged.df_hz.val", 2.50, 4.17, 2.16, 5.00),
        ("blocks_bridged.ritmo.rr_cv", 0.15, 0.40, 0.10, 0.55),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.25, 0.65, 0.20, 0.75),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.08, 0.35, 0.05, 0.50),

        # -------- ORGANIZACIÓN (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01", 0.30, 0.60, 0.20, 0.70),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.30, 0.60, 0.20, 0.70),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.25, 0.50, 0.15, 0.60),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.30, 0.55, 0.20, 0.65),

        # -------- MORFOLOGÍA (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 120.0, 250.0, 110.0, 280.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.40, 0.80, 0.30, 0.85),
    ],
}

def evaluate_torsades_v10(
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
