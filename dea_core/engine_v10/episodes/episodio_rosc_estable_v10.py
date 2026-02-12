from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'ROSC_STABLE'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        ("blocks_bridged.sqi.score01",                 0.72, 0.96, 0.55, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",   0.60, 0.93, 0.45, 0.95),
        ("blocks_raw._base_metrics.sqi.clipping_pct",  0.00, 0.8, 0.00, 2.0),
        # tol_lo un poco más bajo para bordes/quantización sin abrir “paraguas”
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",  0.06, 0.22, 0.05, 0.35),

        # -------- ENERGÍA — Recuperación real (2 Hits) --------
        ("blocks_bridged.energia.ene01",               0.48, 0.88, 0.35, 0.92),
        ("blocks_bridged.energia.ene_pct",             0.14, 0.42, 0.09, 0.48),

        # -------- AMPLITUD — Perfusión adecuada (2 Hits) --------
        ("blocks_bridged.amplitud.val",                0.25, 1.30, 0.15, 1.50),
        ("blocks_raw._base_metrics.amp_ptp_mv",        0.50, 3.20, 0.35, 4.00),

        # -------- RR / DINÁMICA — DOMICILIO 60–110 LPM (5 Hits) --------
        ("blocks_bridged.ritmo.lpm",                   60.0, 110.0, 50.0, 130.0),
        # 60–110 lpm -> 1.00–1.83 Hz; 50–130 lpm -> 0.83–2.17 Hz
        ("blocks_bridged.df_hz.val",                   1.00, 1.83, 0.83, 2.17),

        # Variabilidad fisiológica moderada (ROSC no es metronómico)
        ("blocks_bridged.ritmo.rr_cv",  0.03, 0.14, 0.02, 0.22),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.10, 0.38, 0.08, 0.48),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00, 0.10, 0.00, 0.18),

        # -------- ORGANIZACIÓN — Alta y estable (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",  0.68, 0.94, 0.55, 0.96),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.65, 0.94, 0.50, 0.96),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.70, 0.96, 0.55, 0.97),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.70, 0.96, 0.55, 0.97),

        # -------- MORFOLOGÍA — QRS estrecho (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",  80.0, 120.0, 75.0, 140.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.70, 0.94, 0.55, 0.96),
    ],
}

def evaluate_rosc_stable_v10(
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
