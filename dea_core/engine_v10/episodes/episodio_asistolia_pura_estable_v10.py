from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "ASYSTOLE_PURE_STABLE"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE --------
        ("blocks_bridged.sqi.score01",                         0.70, 0.98, 0.55, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.12, 0.45, 0.12, 0.55),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 0.3, 0.00, 1.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.12, 0.35, 0.12, 0.45),

        # -------- ENE --------
        ("blocks_bridged.energia.ene01",                       0.02, 0.18, 0.02, 0.25),
        ("blocks_bridged.energia.ene_pct",                     0.005, 0.060, 0.005, 0.100),

        # -------- AMP --------
        ("blocks_bridged.amplitud.val",                        0.00, 0.06, 0.00, 0.08),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.00, 0.12, 0.00, 0.18),

        # -------- RR --------
        ("blocks_bridged.ritmo.lpm",                           0.0, 0.0, 0.0, 10.0),
        ("blocks_bridged.df_hz.val",                           0.0, 0.25, 0.0, 0.50),
        # asistolia: si el motor “estima RR”, debe ser muy inestable / poco confiable
        ("blocks_bridged.ritmo.rr_cv",                         0.40, 1.20, 0.25, 1.50),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.50, 1.20, 0.35, 1.50),
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.00, 0.15, 0.00, 0.25),

        # -------- ORG --------
        ("blocks_bridged.organizacion.details.org01",          0.00, 0.10, 0.00, 0.15),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.05, 0.30, 0.05, 0.40),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.00, 0.25, 0.00, 0.35),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.10, 0.40, 0.10, 0.50),

        # -------- MORFO --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",      -1.0, 50.0, -1.0, 80.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.00, 0.18, 0.00, 0.25),
    ],
}

def evaluate_asystole_pure_stable_v10(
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
