from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "SVT_ABERRANTE_BBB"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        ("blocks_bridged.sqi.score01",                 0.72, 0.94, 0.58, 0.96),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",   0.48, 0.88, 0.38, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct",  0.00, 1.0, 0.00, 2.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",  0.07, 0.24, 0.06, 0.32),

        # -------- ENERGÍA (2 Hits) --------
        ("blocks_bridged.energia.ene01",               0.55, 0.90, 0.42, 0.94),
        ("blocks_bridged.energia.ene_pct",             0.14, 0.42, 0.10, 0.46),

        # -------- AMPLITUD (2 Hits) --------
        ("blocks_bridged.amplitud.val",                0.25, 1.35, 0.18, 1.45),
        ("blocks_raw._base_metrics.amp_ptp_mv",        0.55, 3.50, 0.40, 4.20),

        # -------- RR / DINÁMICA — SVT rápida metronómica (5 Hits) --------
        # 150–220 lpm ↔ 2.50–3.67 Hz
        ("blocks_bridged.ritmo.lpm",                   150.0, 220.0, 130.0, 240.0),
        ("blocks_bridged.df_hz.val",                   2.50, 3.67, 2.16, 4.00),

        # Ultra-regularidad SVT (separador frente a VT organizada)
        ("blocks_bridged.ritmo.rr_cv",  0.01, 0.10, 0.01, 0.15),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.08, 0.28, 0.05, 0.38),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.03, 0.15, 0.02, 0.22),

        # -------- ORGANIZACIÓN — Bloqueo fijo / vía estable (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",  0.75, 0.96, 0.65, 0.97),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.72, 0.96, 0.60, 0.97),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.78, 0.97, 0.65, 0.98),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.78, 0.97, 0.65, 0.98),

        # -------- MORFOLOGÍA — QRS ancho por BBB (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",  130.0, 200.0, 125.0, 220.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.70, 0.94, 0.58, 0.96),
    ],
}

def evaluate_svt_aberrante_bbb_v10(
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
