from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "POST_SHOCK_REPERFUSION_SIGNATURE"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # =========================================================
        # GATE / CALIDAD — ECG legible post-desfibrilación
        # =========================================================
        ('blocks_bridged.sqi.score01',                 0.625, 0.92, 0.45, 0.94),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio',   0.48, 0.87, 0.38, 0.90),
        # Post-shock: clipping algo mayor es fisiológico
        ('blocks_raw._base_metrics.sqi.clipping_pct',  0.00, 1.8, 0.00, 4.0),
        # Flatness algo elevada por artefacto residual / stunning
        ('blocks_raw._base_metrics.df_hz.spectral_flatness',  0.11, 0.34, 0.09, 0.42),

        # =========================================================
        # ENERGÍA — Stunning miocárdico post-choque
        # =========================================================
        ('blocks_bridged.energia.ene01',               0.4225, 0.875, 0.32, 0.93),
        ('blocks_bridged.energia.ene_pct',             0.095, 0.385, 0.065, 0.47),

        # =========================================================
        # AMPLITUD — Voltage loss típico post-DF
        # =========================================================
        ('blocks_bridged.amplitud.val',                0.18, 1.15, 0.13, 1.45),
        ('blocks_raw._base_metrics.amp_ptp_mv',        0.45, 2.85, 0.35, 4.00),

        # =========================================================
        # RR / DINÁMICA — Firma de reperfusión
        # =========================================================
        # Taquicardia reactiva post-ROSC
        ('blocks_bridged.ritmo.lpm',                   95.0, 165.0, 80.0, 185.0),

        # 95–165 lpm ≈ 1.58–2.75 Hz
        # tol_hi alineado con 180 lpm → 3.00 Hz (sin paraguas)
        ('blocks_bridged.df_hz.val',                   1.58, 2.75, 1.30, 3.00),

        # Inestabilidad moderada propia del reordenamiento
        ('blocks_bridged.ritmo.rr_cv',  0.095, 0.245, 0.055, 0.33),

        # Entropía media-alta: recuperación con irregularidad
        ('blocks_bridged.ritmo.rr_cond_entropy_01',  0.23, 0.57, 0.13, 0.67),

        # Algunos RR cortos permitidos en taquicardia reactiva
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.055, 0.195, 0.045, 0.295),

        # =========================================================
        # ORGANIZACIÓN — Ritmo estableciéndose
        # =========================================================
        ('blocks_bridged.organizacion.details.org01',  0.42, 0.72, 0.32, 0.80),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence',  0.38, 0.72, 0.28, 0.82),
        # Consistencia morfológica buena: SVT recuperándose
        ('blocks_bridged.organizacion.details.morph_consistency_01',  0.58, 0.91, 0.48, 0.93),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max',  0.57, 0.87, 0.47, 0.91),

        # =========================================================
        # MORFOLOGÍA — Muro SVT estrecho
        # =========================================================
        # QRS estrechos confirman reperfusión supraventricular
        ('blocks_bridged.morfologia.details.qrs_width_ms',  78.0, 118.0, 75.0, 145.0),

        # QRS detectables aunque atenuados por stunning
        ('blocks_bridged.morfologia.details.qrs_confidence_adj',  0.62, 0.91, 0.52, 0.93),
    ],
}

def evaluate_post_shock_reperfusion_signature_v10(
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
