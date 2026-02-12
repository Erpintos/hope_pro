from __future__ import annotations
from typing import Any, Dict, List
from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "BRADICARDIA_SINUSAL"

CFG: Dict[str, Any] = {
"policy": "VETO_SHOCK",
# (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE (señal diagnóstica de alta calidad) --------
        ("blocks_bridged.sqi.score01", 0.75, 0.98, 0.60, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.60, 0.95, 0.45, 0.95),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 0.5, 0.00, 1.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.06, 0.20, 0.05, 0.30),

        # -------- ENERGÍA (sinusal, no ventricular) --------
        ("blocks_bridged.energia.ene01", 0.40, 0.80, 0.30, 0.85),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.38, 0.08, 0.45),

        # -------- AMPLITUD (QRS normal) --------
        ("blocks_bridged.amplitud.val", 0.20, 1.20, 0.12, 1.30),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.45, 2.80, 0.35, 3.00),

        # -------- RITMO (BRADICARDIA SINUSAL REAL) --------
        # Tol_lo bajado a 28 LPM para bradicardia sinusal severa
        ("blocks_bridged.ritmo.lpm", 35.0, 55.0, 28.0, 58.0),
        ("blocks_bridged.df_hz.val", 0.60, 0.95, 0.55, 1.05),

        # -------- REGULARIDAD (sinusal + arritmia respiratoria) --------
        # Central más estrecho; variabilidad mayor queda en tolerancia
        ("blocks_bridged.ritmo.rr_cv", 0.02, 0.08, 0.01, 0.15),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.08, 0.30, 0.05, 0.40),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00, 0.05, 0.00, 0.10),

        # -------- ORGANIZACIÓN (alta, supraventricular) --------
        ("blocks_bridged.organizacion.details.org01", 0.75, 0.96, 0.65, 0.97),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.65, 0.95, 0.55, 0.96),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.75, 0.98, 0.60, 0.98),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.75, 0.98, 0.60, 0.98),

        # -------- MORFOLOGÍA (MURO CRÍTICO: QRS ESTRECHO) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 80.0, 110.0, 70.0, 120.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.72, 0.95, 0.55, 0.95),
    ],
}


def evaluate_bradicardia_sinusal_v10(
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
