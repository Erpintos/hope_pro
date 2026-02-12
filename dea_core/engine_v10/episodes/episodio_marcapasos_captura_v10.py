from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'MARCAPASOS_CAPTURA_EFECTIVA'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (integridad para espiga + captura) --------
        ("blocks_bridged.sqi.score01", 0.65, 0.93, 0.40, 0.95),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", 0.50, 0.88, 0.30, 0.90),
        ("blocks_raw._base_metrics.sqi.clipping_pct", 0.00, 1.5, 0.00, 3.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", 0.10, 0.30, 0.08, 0.45),

        # -------- ENERGÍA (captura ventricular efectiva) --------
        ("blocks_bridged.energia.ene01", 0.45, 0.85, 0.30, 0.88),
        ("blocks_bridged.energia.ene_pct", 0.12, 0.38, 0.06, 0.42),

        # -------- AMPLITUD (QRS paced visible, sin extremos irreales) --------
        ("blocks_bridged.amplitud.val", 0.25, 1.45, 0.15, 1.50),
        ("blocks_raw._base_metrics.amp_ptp_mv", 0.60, 3.80, 0.30, 4.20),

        # -------- RR / DINÁMICA (DOMICILIO: pacing 62–88 LPM metronómico) --------
        ("blocks_bridged.ritmo.lpm", 62.0, 88.0, 40.0, 120.0),
        # 62–88 LPM ≈ 1.03–1.47 Hz (con margen de medición)
        ("blocks_bridged.df_hz.val", 1.03, 1.50, 0.70, 1.90),
        # Firma de regularidad electrónica (reduce solape biológico)
        ("blocks_bridged.ritmo.rr_cv", 0.01, 0.05, 0.00, 0.10),
        # Secuencia RR casi determinística
        ("blocks_bridged.ritmo.rr_cond_entropy_01", 0.02, 0.15, 0.02, 0.30),
        # Posible fusión / captura intermitente
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00, 0.05, 0.00, 0.10),

        # -------- ORGANIZACIÓN (monomorfismo forzado por el dispositivo) --------
        ("blocks_bridged.organizacion.details.org01", 0.75, 0.98, 0.55, 0.98),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence", 0.70, 0.98, 0.55, 0.98),
        ("blocks_bridged.organizacion.details.morph_consistency_01", 0.75, 0.98, 0.60, 0.98),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max", 0.75, 0.98, 0.60, 0.98),

        # -------- MORFOLOGÍA (QRS paced ventricular típico) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms", 142.0, 208.0, 120.0, 240.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.65, 0.95, 0.45, 0.95),
    ],
}

def evaluate_marcapasos_captura_v10(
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
