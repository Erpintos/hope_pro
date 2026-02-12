from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'ATRIAL_FLUTTER'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
# (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # =====================================================================
        # GATE BLANDO — ver periodicidad auricular (ondas F)
        # =====================================================================
        ("blocks_bridged.sqi.score01", 0.65, 0.95, 0.50, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.50, 0.88, 0.40, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.0, 0.00, 2.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.07, 0.28, 0.06, 0.35),

        # =====================================================================
        # ENERGÍA / AMPLITUD — supraventricular suficiente
        # =====================================================================
        ("blocks_bridged.energia.ene01", 0.40, 0.85, 0.30, 0.90),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.38, 0.08, 0.45),
        ("blocks_bridged.amplitud.val", 0.18, 1.10, 0.12, 1.35),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.45, 2.80, 0.35, 3.50),

        # =====================================================================
        # RITMO — flutter conducido 2:1 (clásico)
        # =====================================================================
        ("blocks_bridged.ritmo.lpm", 125.0, 165.0, 105.0, 195.0),
        # Frecuencia auricular dominante (~300/min)
        ("blocks_bridged.df_hz.val", 2.50, 3.10, 2.20, 3.40),

        # =====================================================================
        # REGULARIDAD — firma diferencial vs FA
        # =====================================================================
        ("blocks_bridged.ritmo.rr_cv", 0.012, 0.085, 0.008, 0.16),
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.07, 0.28, 0.05, 0.38),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.01, 0.12, 0.00, 0.18),

        # =====================================================================
        # ORGANIZACIÓN — DOMICILIO DEL FLUTTER
        # =====================================================================
        ("blocks_bridged.organizacion.details.org01", 0.65, 0.92, 0.55, 0.94),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.65, 0.92, 0.55, 0.94),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.72, 0.95, 0.60, 0.97),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.68, 0.93, 0.55, 0.96),

        # =====================================================================
        # MORFOLOGÍA — MURO SVT (seguridad vs TV)
        # =====================================================================
        ("blocks_bridged.morfologia.details.qrs_width_ms", 80.0, 115.0, 70.0, 130.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.68, 0.95, 0.55, 0.97),
    ],
}

def evaluate_flutter_auricular_v10(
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
