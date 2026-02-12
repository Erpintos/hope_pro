from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "PACEMAKER_EFFECTIVE_CAPTURE"

CFG: Dict[str, Any] = {
"policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (integridad suficiente para ver espiga + captura) --------
        ("blocks_bridged.sqi.score01", 0.65, 0.93, 0.45, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.45, 0.80, 0.35, 0.85),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.5, 0.00, 3.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.08, 0.28, 0.08, 0.40),

        # -------- ENERGÍA (captura efectiva: complejos presentes) --------
        ("blocks_bridged.energia.ene01", 0.45, 0.88, 0.30, 0.90),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.33, 0.06, 0.35),

        # -------- AMPLITUD (QRS paced visible, sin “monstruos”) --------
        ("blocks_bridged.amplitud.val", 0.20, 1.35, 0.12, 1.40),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.50, 3.60, 0.40, 4.80),

        # -------- RR / DINÁMICA (DOMICILIO: pacing regular 60–90 lpm) --------
        ("blocks_bridged.ritmo.lpm", 60.0, 90.0, 50.0, 110.0),
        # coherente con 60–90 lpm ≈ 1.0–1.5 Hz (con jitter de medición)
        ("blocks_bridged.df_hz.val", 1.00, 1.60, 0.70, 1.90),
        # firma de regularidad artificial (cuarzo electrónico)
        ("blocks_bridged.ritmo.rr_cv", 0.01, 0.06, 0.01, 0.15),
        # secuencia RR casi determinística
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.05, 0.20, 0.05, 0.35),
        # permite fusión / PVCs ocasionales sin romper pacing
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.05, 0.25, 0.04, 0.38),

        # -------- ORGANIZACIÓN (monomorfismo forzado por el dispositivo) --------
        ("blocks_bridged.organizacion.details.org01", 0.70, 0.95, 0.55, 0.95),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.60, 0.92, 0.50, 0.95),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.65, 0.95, 0.50, 0.95),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.65, 0.95, 0.50, 0.95),

        # -------- MORFOLOGÍA (paced ventricular típico) --------
        # QRS ancho característico de estimulación ventricular (captura RV)
        ("blocks_bridged.morfologia.details.qrs_width_ms", 132.0, 188.0, 100.0, 220.0),
        # confianza en detección del complejo paced
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.60, 0.88, 0.45, 0.88),
    ],
}

def evaluate_marcapasos_captura_efectiva_v10(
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
