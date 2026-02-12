from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'SVT_REGULAR_PURE'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        # Exigencia de limpieza máxima para validar el metrónomo biológico
        ("blocks_bridged.sqi.score01",                 0.75, 0.96, 0.60, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",   0.55, 0.90, 0.40, 0.95),
        ("blocks_raw._base_metrics.sqi.clipping_pct",  0.00, 0.8, 0.00, 2.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",  0.07, 0.25, 0.05, 0.35),

        # -------- ENERGÍA — Ritmo Perfundido (2 Hits) --------
        ("blocks_bridged.energia.ene01",               0.50, 0.88, 0.38, 0.92),
        ("blocks_bridged.energia.ene_pct",             0.14, 0.40, 0.10, 0.45),

        # -------- AMPLITUD (2 Hits) --------
        ("blocks_bridged.amplitud.val",                0.25, 1.15, 0.15, 1.30),
        ("blocks_raw._base_metrics.amp_ptp_mv",        0.45, 3.00, 0.35, 3.80),

        # -------- RR / DINÁMICA — METRÓNOMO ABSOLUTO (5 Hits) --------
        # SVT rápida y perfectamente regular (reentrada pura)
        ("blocks_bridged.ritmo.lpm",                  140.0, 220.0, 120.0, 240.0),
        ("blocks_bridged.df_hz.val",                   2.33, 3.67, 2.00, 4.00),

        # Ultra-regularidad extrema (separa de RSA y VT organizada)
        ("blocks_bridged.ritmo.rr_cv",               0.01, 0.05, 0.00, 0.10),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.05, 0.20, 0.03, 0.30),
        ("blocks_bridged.twave.metrics.rr_short_frac",              0.00, 0.10, 0.00, 0.18),

        # -------- ORGANIZACIÓN — PUREZA MÁXIMA (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",                       0.80, 0.97, 0.65, 0.98),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.78, 0.97, 0.65, 0.98),
        ("blocks_bridged.organizacion.details.morph_consistency_01",        0.75, 0.96, 0.60, 0.97),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.75, 0.96, 0.60, 0.97),

        # -------- MORFOLOGÍA — MURO SVT ESTRECHO (2 Hits) --------
        # Si se ensancha → deja de ser “pura”
        ("blocks_bridged.morfologia.details.qrs_width_ms",   80.0, 110.0, 75.0, 125.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.75, 0.96, 0.60, 0.97),
    ],
}

def evaluate_svt_regular_pure_v10(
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
