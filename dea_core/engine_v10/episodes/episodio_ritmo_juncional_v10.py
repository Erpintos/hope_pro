from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "RITMO_JUNCIONAL_NODAL"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        # Señal suficientemente limpia para validar juncional (ausencia/atipia de onda P)
        ("blocks_bridged.sqi.score01",                 0.745, 0.955, 0.60, 0.96),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",   0.57,  0.91,  0.45, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct",  0.00,  0.7, 0.00, 1.4),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",  0.055, 0.195, 0.05, 0.28),

        # -------- ENERGÍA (2 Hits) --------
        # Ritmo supraventricular con perfusión estable
        ("blocks_bridged.energia.ene01",               0.46,  0.86,  0.36, 0.87),
        ("blocks_bridged.energia.ene_pct",             0.125, 0.395, 0.08, 0.41),

        # -------- AMPLITUD (2 Hits) --------
        # Amplitud fisiológica: evita colisión con PEA/agónico
        ("blocks_bridged.amplitud.val",                0.205, 1.02,  0.15, 1.05),
        ("blocks_raw._base_metrics.amp_ptp_mv",        0.42,  2.70,  0.40, 3.30),

        # -------- RR / DINÁMICA — DOMICILIO 40–60 LPM (5 Hits) --------
        ("blocks_bridged.ritmo.lpm",                   40.0,  60.0,  35.0, 70.0),
        # 40–60 lpm -> 0.67–1.00 Hz; 35–70 lpm -> 0.58–1.17 Hz
        ("blocks_bridged.df_hz.val",                   0.67,  1.00,  0.58, 1.17),

        # Ultra-regularidad metronómica (diferenciador clave vs sinusal)
        ("blocks_bridged.ritmo.rr_cv",  0.012, 0.075, 0.01, 0.115),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.048, 0.245, 0.04, 0.36),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00,  0.075, 0.00, 0.115),

        # -------- ORGANIZACIÓN — Monomórfico nodal (4 Hits) --------
        ("blocks_bridged.organizacion.details.org01",  0.67,  0.935, 0.55, 0.94),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.62,  0.925, 0.50, 0.96),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.72,  0.965, 0.60, 0.97),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.72,  0.955, 0.60, 0.96),

        # -------- MORFOLOGÍA — Muro SVT estrecho (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",  78.0, 115.0, 75.0, 125.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.72, 0.94,  0.60, 0.95),
    ],
}

def evaluate_ritmo_juncional_v10(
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
