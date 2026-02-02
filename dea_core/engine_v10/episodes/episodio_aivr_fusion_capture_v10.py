from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "AIVR_FUSION_CAPTURE"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD --------
        ("blocks_bridged.sqi.score01", 0.60, 0.95, 0.45, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.45, 0.85, 0.35, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.010, 0.00, 0.025),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.10, 0.30, 0.10, 0.45),

        # -------- ENERGÍA --------
        ("blocks_bridged.energia.ene01", 0.35, 0.75, 0.25, 0.75),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.35, 0.07, 0.35),

        # -------- AMPLITUD --------
        ("blocks_bridged.amplitud.val", 0.25, 1.50, 0.20, 1.80),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.60, 3.50, 0.50, 4.20),

        # -------- RR / FRECUENCIA --------
        ("blocks_bridged.ritmo.lpm", 30.0, 80.0, 25.0, 100.0),
        ("blocks_bridged.df_hz.val", 0.5, 1.3, 0.4, 1.7),
        ("blocks_bridged.organizacion.details.rr_cv", 0.03, 0.12, 0.03, 0.20),
        ("blocks_bridged.organizacion.details.rr_cond_entropy_01", 0.10, 0.35, 0.10, 0.50),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.05, 0.20, 0.05, 0.30),

        # -------- ORGANIZACIÓN --------
        ("blocks_bridged.organizacion.details.org01", 0.45, 0.75, 0.30, 0.75),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.40, 0.75, 0.30, 0.75),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.35, 0.65, 0.25, 0.70),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.40, 0.70, 0.30, 0.75),

        # -------- MORFOLOGÍA --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 140.0, 220.0, 120.0, 240.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.55, 0.90, 0.40, 0.90),
    ],
}


def evaluate_aivr_fusion_capture_v10(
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
