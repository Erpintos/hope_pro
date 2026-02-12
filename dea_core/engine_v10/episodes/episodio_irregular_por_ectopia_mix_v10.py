from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "IRREGULAR_BY_ECTOPY_MIX"

CFG: Dict[str, Any] = {
"policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (alta, para separar mezcla morfológica real) --------
        ("blocks_bridged.sqi.score01", 0.72, 0.95, 0.55, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.60, 0.92, 0.45, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.8, 0.00, 2.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.08, 0.26, 0.07, 0.35),

        # -------- ENERGÍA (variabilidad por ectopia, sin llegar a caos) --------
        ("blocks_bridged.energia.ene01", 0.48, 0.85, 0.35, 0.90),
        ("blocks_bridged.energia.ene_pct", 0.12, 0.45, 0.08, 0.55),

        # -------- AMPLITUD (picos por PVCs frecuentes) --------
        ("blocks_bridged.amplitud.val", 0.20, 1.40, 0.15, 1.60),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.55, 3.50, 0.45, 4.20),

        # -------- RR / DINÁMICA (irregularidad moderada-alta por mezcla ectópica) --------
        ("blocks_bridged.ritmo.lpm", 60.0, 112.0, 45.0, 140.0),
        ("blocks_bridged.df_hz.val", 0.95, 1.90, 0.60, 2.40),
        ("blocks_bridged.ritmo.rr_cv", 0.11, 0.24, 0.06, 0.32),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.20, 0.55, 0.15, 0.65),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.05, 0.25, 0.04, 0.35),

        # -------- ORGANIZACIÓN (intermedia: no FA, no ritmo limpio) --------
        ("blocks_bridged.organizacion.details.org01", 0.45, 0.75, 0.35, 0.85),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.35, 0.78, 0.25, 0.88),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.45, 0.88, 0.35, 0.92),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.45, 0.85, 0.35, 0.92),

        # -------- MORFOLOGÍA (muro permisivo para PVCs) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 88.0, 148.0, 80.0, 170.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.65, 0.90, 0.50, 0.95),
    ],
}

def evaluate_irregular_por_ectopia_mix_v10(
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
