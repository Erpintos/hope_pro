from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'EXTREME_BRADY_ESCAPE_NON_IDIO'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
    "vars": [
        # -------- GATE (Señal de alta calidad para diagnóstico crítico) --------
        ("blocks_bridged.sqi.score01", 0.75, 0.98, 0.65, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.65, 0.96, 0.50, 0.97),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.5, 0.00, 1.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.06, 0.20, 0.05, 0.30),

        # -------- ENERGÍA / AMPLITUD (baja por frecuencia extrema) --------
        ("blocks_bridged.energia.ene01", 0.25, 0.65, 0.18, 0.75),
        ("blocks_bridged.energia.ene_pct", 0.08, 0.30, 0.06, 0.38),
        ("blocks_bridged.amplitud.val", 0.15, 0.95, 0.10, 1.10),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.35, 1.80, 0.25, 2.20),

        # -------- RITMO (BRADICARDIA SINUSAL EXTREMA) --------
        ("blocks_bridged.ritmo.lpm", 25.0, 40.0, 20.0, 45.0),
        ("blocks_bridged.df_hz.val", 0.42, 0.67, 0.35, 0.70),  # <- tol_hi 0.75 -> 0.70

        # -------- REGULARIDAD (muy lenta y muy estable) --------
        ("blocks_bridged.ritmo.rr_cv", 0.01, 0.06, 0.005, 0.12),  # <- central_hi 0.08 -> 0.06
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.05, 0.25, 0.03, 0.35),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00, 0.05, 0.00, 0.10),

        # -------- ORGANIZACIÓN (marcapasos fisiológico dominante) --------
        ("blocks_bridged.organizacion.details.org01", 0.75, 0.96, 0.65, 0.97),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.70, 0.94, 0.60, 0.96),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.75, 0.97, 0.65, 0.98),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.75, 0.96, 0.65, 0.97),

        # -------- MORFOLOGÍA (MURO: QRS ESTRECHO) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 70.0, 110.0, 65.0, 115.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.72, 0.96, 0.60, 0.97),
    ],
}


def evaluate_extreme_brady_escape_v10(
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
