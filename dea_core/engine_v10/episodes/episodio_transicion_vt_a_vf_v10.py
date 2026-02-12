from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "VT_TO_VF_DEGENERATION"

CFG: Dict[str, Any] = {
    "policy": 'ALLOW_SHOCK',
    "vars": [
        # ---------------- GATE (4) ----------------
        ("blocks_bridged.sqi.score01",                         0.52, 0.90, 0.42, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.42, 0.85, 0.32, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 2.0, 0.00, 4.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.12, 0.48, 0.06, 0.60),

        # ---------------- ENE (2) ----------------
        ("blocks_bridged.energia.ene01",                       0.42, 0.92, 0.28, 0.92),
        ("blocks_bridged.energia.ene_pct",                     0.09, 0.40, 0.06, 0.40),

        # ---------------- AMP (2) ----------------
        ("blocks_bridged.amplitud.val",                        0.18, 1.50, 0.13, 1.50),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.45, 4.00, 0.32, 5.00),

        # ---------------- RR (5) ----------------
        ("blocks_bridged.ritmo.lpm",                           120.0, 260.0, 100.0, 300.0),
        ("blocks_bridged.df_hz.val",                           2.00, 9.20, 1.80, 10.50),
        ("blocks_bridged.ritmo.rr_cv",                         0.08, 0.45, 0.05, 0.60),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.12, 0.65, 0.08, 0.80),
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.18, 0.72, 0.13, 0.82),

        # ---------------- ORG (4) ----------------
        ("blocks_bridged.organizacion.details.org01",          0.00, 0.38, 0.00, 0.55),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.08, 0.50, 0.08, 0.60),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.00, 0.45, 0.00, 0.60),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.15, 0.65, 0.15, 0.75),

        # ---------------- MORFO (2) ----------------
        ("blocks_bridged.morfologia.details.qrs_width_ms",     110.0, 240.0, 100.0, 280.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.02, 0.45, 0.02, 0.55),
    ],
}

def evaluate_transicion_vt_a_vf_v10(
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
