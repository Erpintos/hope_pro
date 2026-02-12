from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "AFLUTTER_VARIABLE_CONDUCTION_3TO1_5TO1"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # =====================================================================
        # GATE — calidad suficiente para ver ondas F (gate blando)
        # =====================================================================
        ("blocks_bridged.sqi.score01", 0.65, 0.95, 0.50, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.52, 0.88, 0.42, 0.92),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.2, 0.00, 2.5),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.08, 0.30, 0.07, 0.38),

        # =====================================================================
        # ENERGÍA / AMPLITUD — SVT existe, no es núcleo diagnóstico
        # =====================================================================
        ("blocks_bridged.energia.ene01", 0.35, 0.80, 0.25, 0.88),
        ("blocks_bridged.energia.ene_pct", 0.08, 0.40, 0.06, 0.45),
        ("blocks_bridged.amplitud.val", 0.18, 1.15, 0.12, 1.35),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.45, 3.00, 0.35, 3.80),

        # =====================================================================
        # RITMO — conducción ventricular 3:1 a 5:1
        # =====================================================================
        # Pico clínico ~80–100 LPM
        ("blocks_bridged.ritmo.lpm", 65.0, 110.0, 55.0, 120.0),

        # Frecuencia ventricular dominante (Hz ≈ lpm / 60)
        ("blocks_bridged.df_hz.val", 1.15, 1.75, 0.95, 1.95),

        # =====================================================================
        # IRREGULARIDAD — firma Wenckebach / bloqueo variable (NO FA)
        # =====================================================================
        # CV intermedio: más que flutter 2:1, menos que FA
        ("blocks_bridged.ritmo.rr_cv", 0.12, 0.26, 0.09, 0.32),

        # Entropía media por patrón de bloqueo rítmico
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.28, 0.52, 0.22, 0.62),

        # RR cortos: pueden existir, pero no dominan (no ectopia)
        ("blocks_bridged.twave.metrics.rr_short_frac",  0.03, 0.22, 0.01, 0.30),

        # =====================================================================
        # ORGANIZACIÓN — intermedia-alta (menor que 2:1, mayor que FA)
        # =====================================================================
        ("blocks_bridged.organizacion.details.org01",  0.48, 0.78, 0.40, 0.85),

        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.45, 0.82, 0.38, 0.88),

        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.60, 0.95, 0.50, 0.95),

        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.55, 0.90, 0.45, 0.92),

        # =====================================================================
        # MORFOLOGÍA — MURO SVT (protección frente a TV)
        # =====================================================================
        # Central estricto; tolerancia permite aberrancia
        ("blocks_bridged.morfologia.details.qrs_width_ms",  80.0, 120.0, 70.0, 150.0),

        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.60, 0.90, 0.50, 0.90),
    ],
}

def evaluate_flutter_conduccion_variable_3a5_v10(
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
