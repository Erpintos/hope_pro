from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = "NSVT_SHORT_RUNS"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE --------
        ("blocks_bridged.sqi.score01", 0.60, 0.92, 0.45, 0.92),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.45, 0.85, 0.35, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.020, 0.00, 0.040),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.08, 0.30, 0.08, 0.40),

        # -------- ENE --------
        ("blocks_bridged.energia.ene01", 0.35, 0.90, 0.25, 0.90),
        ("blocks_bridged.energia.ene_pct", 0.08, 0.35, 0.06, 0.35),

        # -------- AMP --------
        ("blocks_bridged.amplitud.val", 0.18, 1.50, 0.12, 1.50),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.40, 4.20, 0.40, 5.50),

        # -------- RR/FREC (firma de salva) --------
        ("blocks_bridged.ritmo.lpm", 140.0, 220.0, 120.0, 240.0),
        ("blocks_bridged.df_hz.val", 2.3, 3.7, 2.0, 4.2),

        # Métricas mixtas
        ("blocks_bridged.organizacion.details.rr_cv", 0.05, 0.22, 0.05, 0.30),
        ("blocks_bridged.organizacion.details.rr_cond_entropy_01", 0.15, 0.55, 0.15, 0.65),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.06, 0.30, 0.06, 0.40),

        # -------- ORG (mixto por transición) --------
        ("blocks_bridged.organizacion.details.org01", 0.35, 0.85, 0.25, 0.90),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.35, 0.85, 0.25, 0.92),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.35, 0.90, 0.25, 0.92),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.45, 0.85, 0.35, 0.90),

        # -------- MORFO (VT durante salva) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 130.0, 240.0, 120.0, 260.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.45, 0.85, 0.35, 0.85),
    ],
}


def evaluate_nsvt_short_runs_v10(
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
