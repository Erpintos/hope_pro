from __future__ import annotations
from typing import Any, Dict, List
import math

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "VF_FINA"

CFG: Dict[str, Any] = {
    "policy": "ALLOW_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # ---------------- GATE (4) ----------------
        ("blocks_bridged.sqi.score01",                         0.35, 0.90, 0.25, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.15, 0.65, 0.10, 0.65),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 1.0, 0.00, 3.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.18, 0.55, 0.18, 0.68),  # ruta corregida

        # ---------------- ENE (2) ----------------
        ("blocks_bridged.energia.ene01",                       0.10, 0.45, 0.07, 0.45),
        ("blocks_bridged.energia.ene_pct",                     0.025, 0.18, 0.015, 0.18),

        # ---------------- AMP (2) ----------------
        ("blocks_bridged.amplitud.val",                        0.045, 0.25, 0.025, 0.25),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.09,  0.60, 0.07,  0.60),

        # ---------------- RR (5) ----------------
        ("blocks_bridged.ritmo.lpm",                           120.0, 420.0, 90.0, 480.0),
        ("blocks_bridged.df_hz.val",                           3.50,  9.00, 3.50, 11.0),
        ("blocks_bridged.ritmo.rr_cv",                         0.12,  0.60, 0.08, 0.75),   # sin inf
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.25,  0.85, 0.18, 0.95),   # sin inf
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.20,  0.70, 0.20, 0.85),

        # ---------------- ORG (4) ----------------
        ("blocks_bridged.organizacion.details.org01",          0.00, 0.25, 0.00, 0.30),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.10, 0.40, 0.10, 0.55),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.00, 0.30, 0.00, 0.45),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.15, 0.45, 0.15, 0.60),

        # ---------------- MORFO (2) ----------------
        ("blocks_bridged.morfologia.details.qrs_width_ms",      0.0,  120.0, 0.0,  160.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.02, 0.30, 0.02, 0.40),
    ],
}

def evaluate_vf_fina_v10(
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
