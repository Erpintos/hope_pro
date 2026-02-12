from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "AIVR_FUSION_CAPTURE"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars":[
        # -------- GATE / CALIDAD --------
        # Señal suficientemente buena para ver QRS, pero no "limpia perfecta"
        ("blocks_bridged.sqi.score01", 0.60, 0.95, 0.45, 0.96),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.50, 0.88, 0.40, 0.90),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.0, 0.00, 2.5),
        # Flatness baja–media: ritmo estructurado, no caótico
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.08, 0.28, 0.07, 0.38),

        # -------- ENERGÍA --------
        # Energía media: mayor que escape, menor que VT
        ("blocks_bridged.energia.ene01", 0.30, 0.70, 0.22, 0.78),
        ("blocks_bridged.energia.ene_pct", 0.10, 0.38, 0.07, 0.45),

        # -------- AMPLITUD --------
        # Visible, ventricular, pero no enorme
        ("blocks_bridged.amplitud.val", 0.25, 1.50, 0.20, 1.90),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.60, 3.50, 0.50, 4.20),

        # -------- RITMO (AIVR típico) --------
        # Zona clásica: más lento que VT, más rápido que escape
        ("blocks_bridged.ritmo.lpm", 40.0, 95.0, 30.0, 110.0),
        ("blocks_bridged.df_hz.val", 0.65, 1.65, 0.50, 1.85),

        # -------- REGULARIDAD --------
        # Regular, pero con fusión/captura (no perfecto)
        ("blocks_bridged.organizacion.details.rr_cv", 0.03, 0.14, 0.02, 0.22),
        ("blocks_bridged.organizacion.details.rr_cond_entropy_01", 0.10, 0.40, 0.08, 0.55),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.05, 0.22, 0.03, 0.32),

        # -------- ORGANIZACIÓN --------
        # Moderada–alta, pero nunca “perfecta” como flutter
        ("blocks_bridged.organizacion.details.org01", 0.40, 0.75, 0.30, 0.85),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.35, 0.75, 0.30, 0.85),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.35, 0.70, 0.28, 0.80),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.35, 0.75, 0.30, 0.85),

        # -------- MORFOLOGÍA --------
        # Ventricular ancho, pero no extremo (anti-VT rápida)
        ("blocks_bridged.morfologia.details.qrs_width_ms", 140.0, 230.0, 120.0, 250.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.55, 0.90, 0.45, 0.94),
    ],
}


def evaluate_aivr_fusion_capture_v10(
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
