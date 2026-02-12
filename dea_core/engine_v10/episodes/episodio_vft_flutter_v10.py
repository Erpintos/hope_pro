from __future__ import annotations
from typing import Any, Dict, List
import math

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "VFLUTTER_VENTRICULAR"

CFG: Dict[str, Any] = {
    "policy": "ALLOW_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        ("blocks_bridged.sqi.score01",                         0.55, 0.90, 0.40, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.35, 0.85, 0.20, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 2.0, 0.00, 5.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.10, 0.30, 0.10, 0.42),

        # -------- ENERGÍA (2 Hits) --------
        ("blocks_bridged.energia.ene01",                       0.55, 0.90, 0.40, 0.95),
        ("blocks_bridged.energia.ene_pct",                     0.10, 0.35, 0.06, 0.35),

        # -------- AMPLITUD (2 Hits) --------
        ("blocks_bridged.amplitud.val",                        0.20, 0.90, 0.12, 0.90),
        # micro: tolerancia alta para picos benignos
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.60, 2.50, 0.50, 3.20),

        # -------- FRECUENCIA / RR (5 Hits) --------
        # Flutter rápido, organizado, sin invadir VF
        ("blocks_bridged.ritmo.lpm",                           250.0, 405.0, 240.0, 450.0),
        ("blocks_bridged.df_hz.val",                           4.20, 6.70, 4.00, 7.50),
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.15, 0.60, 0.15, 0.75),
        ("blocks_bridged.ritmo.rr_cv",                         0.0, 0.60, 0.00, 0.90),
        
        # -------- ORGANIZACIÓN (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",          0.05, 0.30, 0.00, 0.35),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.45, 0.85, 0.40, 0.90),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.05, 0.35, 0.05, 0.45),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.20, 0.55, 0.20, 0.65),

        # -------- MORFOLOGÍA (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.05, 0.40, 0.05, 0.50),
        # micro: ampliar tolerancia para evitar cortes por medida inestable
        ("blocks_bridged.morfologia.details.qrs_width_ms",      -1.0, 250.0, -1.0, 300.0),
    ],
}

def evaluate_vft_flutter_v10(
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
