from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "VT_ORGANIZADA"

CFG: Dict[str, Any] = {
    "policy": "ALLOW_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD — Integridad para Regularidad (4 Hits) --------
        ("blocks_bridged.sqi.score01",                         0.65, 0.95, 0.45, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.55, 0.90, 0.40, 0.90),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 1.5, 0.00, 3.0),
        # anti-VF / anti-Flutter
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",     0.06, 0.22, 0.06, 0.30),

        # -------- ENERGÍA — Masa Ventricular Shockable (2 Hits) --------
        ("blocks_bridged.energia.ene01",                       0.50, 0.95, 0.35, 0.95),
        ("blocks_bridged.energia.ene_pct",                     0.12, 0.45, 0.08, 0.45),

        # -------- AMPLITUD — Voltaje Shockable Robusto (2 Hits) --------
        ("blocks_bridged.amplitud.val",                        0.25, 1.80, 0.15, 1.80),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.60, 4.50, 0.60, 5.50),

        # -------- FRECUENCIA / RR — El Metrónomo Ventricular (5 Hits) --------
        ("blocks_bridged.ritmo.lpm",                           140.0, 220.0, 110.0, 240.0),
        # micro aceptado: coherencia exacta lpm ↔ Hz
        ("blocks_bridged.df_hz.val",                           2.33, 3.70, 2.00, 4.20),
        ("blocks_bridged.ritmo.rr_cv",                         0.01, 0.08, 0.01, 0.12),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.05, 0.25, 0.05, 0.40),
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.00, 0.12, 0.00, 0.25),

        # -------- ORGANIZACIÓN — Monomorfismo Estricto (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",          0.70, 0.95, 0.55, 0.95),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.65, 0.95, 0.50, 0.95),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.60, 0.95, 0.45, 0.95),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.65, 0.95, 0.50, 0.95),

        # -------- MORFOLOGÍA — Muro de QRS Ancho (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",      140.0, 240.0, 140.0, 260.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.60, 0.92, 0.45, 0.92),
    ],
}

def evaluate_vt_organizada_v10(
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
