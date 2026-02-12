from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'ISOLATED_ECTOPY_PAC_PVC'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
# (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars":[
        # -------- GATE (señal diagnóstica de alta calidad) --------
        ("blocks_bridged.sqi.score01", 0.75, 0.96, 0.60, 0.97),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.55, 0.92, 0.45, 0.94),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.8, 0.00, 1.6),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.06, 0.22, 0.05, 0.28),

        # -------- ENERGÍA / AMPLITUD (normal con picos por ectopia) --------
        ("blocks_bridged.energia.ene01", 0.40, 0.82, 0.30, 0.85),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.40, 0.08, 0.45),
        ("blocks_bridged.amplitud.val", 0.18, 1.40, 0.15, 1.60),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.50, 3.20, 0.40, 4.00),

        # -------- RITMO (base sinusal, no sostenido) --------
        ("blocks_bridged.ritmo.lpm", 58.0, 100.0, 48.0, 120.0),
        ("blocks_bridged.df_hz.val", 0.95, 1.70, 0.85, 2.00),

        # -------- IRREGULARIDAD CLAVE (extrasístoles AISLADAS) --------
        ("blocks_bridged.ritmo.rr_cv", 0.025, 0.11, 0.02, 0.16),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.12, 0.40, 0.08, 0.50),

        # Pausas compensatorias (post-PVC): moderado, no dominante
        ("blocks_bridged.twave.metrics.rr_long_frac", 0.02, 0.12, 0.01, 0.20),

        # -------- ORGANIZACIÓN (alta pero “ensuciada” por mezcla morfológica) --------
        ("blocks_bridged.organizacion.details.org01", 0.60, 0.88, 0.50, 0.92),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.55, 0.85, 0.45, 0.90),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.65, 0.90, 0.55, 0.93),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.60, 0.88, 0.50, 0.92),

        # -------- MORFOLOGÍA (PAC + PVC) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 80.0, 135.0, 70.0, 155.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.65, 0.92, 0.55, 0.94),
    ],
}

def evaluate_extrasistoles_aisladas_v10(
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
