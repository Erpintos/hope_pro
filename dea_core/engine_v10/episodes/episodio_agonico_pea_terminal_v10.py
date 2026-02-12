from __future__ import annotations
from typing import Any, Dict, List
from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "AGONICO_PEA_TERMINAL"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE --------
        ("blocks_bridged.sqi.score01",                         0.40, 0.85, 0.30, 0.90),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.45, 0.85, 0.35, 0.90),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 2.0, 0.00, 4.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.10, 0.45, 0.08, 0.60),

        # -------- ENE --------
        ("blocks_bridged.energia.ene01",                       0.00, 0.25, 0.00, 0.35),
        ("blocks_bridged.energia.ene_pct",                     0.00, 0.12, 0.00, 0.20),

        # -------- AMP --------
        ("blocks_bridged.amplitud.val",                        0.00, 0.35, 0.00, 0.55),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.05, 0.60, 0.03, 0.90),

        # -------- RR --------
        ("blocks_bridged.ritmo.lpm",                           5.0, 45.0, 0.0, 65.0),
        ("blocks_bridged.df_hz.val",                           0.05, 0.75, 0.03, 1.10),
        # PEA terminal: RR muy errático / poco fiable
        ("blocks_bridged.ritmo.rr_cv",                         0.35, 1.00, 0.25, 1.20),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.45, 1.00, 0.35, 1.20),
        # pocos “RR cortos” dominantes (no es VF)
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.00, 0.25, 0.00, 0.40),

        # -------- ORG --------
        ("blocks_bridged.organizacion.details.org01",          0.00, 0.35, 0.00, 0.50),
        # coherencia baja (si fuese alta, sería más “tonal” tipo flutter/VT)
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.05, 0.45, 0.03, 0.60),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.00, 0.35, 0.00, 0.50),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.10, 0.50, 0.05, 0.60),

        # -------- MORFO --------
        # ancho poco estable en terminal: lo dejamos muy permisivo pero acotado (no infinito)
        ("blocks_bridged.morfologia.details.qrs_width_ms",      -1.0, 300.0, -1.0, 400.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.00, 0.55, 0.00, 0.70),
    ],
}

def evaluate_agonico_pea_terminal_v10(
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
