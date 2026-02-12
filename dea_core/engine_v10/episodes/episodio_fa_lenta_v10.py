from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'AF_SLOW_VENTRICULAR_RESPONSE'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
    "vars": [
        # -------- GATE (señal válida; ondas f, no P sinusales) --------
        ("blocks_bridged.sqi.score01", 0.72, 0.96, 0.60, 0.97),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.30, 0.65, 0.20, 0.75),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.0, 0.00, 1.8),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.10, 0.28, 0.08, 0.36),

        # -------- ENERGÍA / AMPLITUD (supraventricular controlada) --------
        ("blocks_bridged.energia.ene01", 0.35, 0.82, 0.28, 0.85),
        ("blocks_bridged.energia.ene_pct", 0.09, 0.38, 0.07, 0.42),
        ("blocks_bridged.amplitud.val", 0.18, 1.10, 0.12, 1.25),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.40, 2.80, 0.30, 3.20),

        # -------- RITMO (FA con respuesta ventricular LENTA) --------
        ("blocks_bridged.ritmo.lpm", 42.0, 72.0, 36.0, 82.0),
        ("blocks_bridged.df_hz.val", 0.70, 1.20, 0.55, 1.45),

        # -------- IRREGULARIDAD (FIRMA ABSOLUTA DE FA) --------
        ("blocks_bridged.ritmo.rr_cv", 0.20, 0.40, 0.15, 0.50),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.50, 0.85, 0.40, 0.92),

        # Mezcla RR cortos/largos típica (no “ectopia frecuente”)
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.05, 0.22, 0.04, 0.28),

        # -------- ORGANIZACIÓN (BAJA por caos auricular) --------
        ("blocks_bridged.organizacion.details.org01", 0.18, 0.52, 0.12, 0.62),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.12, 0.48, 0.10, 0.58),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.50, 0.85, 0.40, 0.90),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.45, 0.82, 0.35, 0.88),

        # -------- MORFOLOGÍA (QRS estrecho supraventricular) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 75.0, 115.0, 70.0, 130.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.65, 0.92, 0.55, 0.95),
    ],
}


def evaluate_fa_lenta_v10(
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
