from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "PEA_ORGANIZED_AESP"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # =========================================================
        # GATE / CALIDAD — ECG creíble
        # =========================================================
        ('blocks_bridged.sqi.score01',                 0.61, 0.94, 0.40, 0.97),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio',   0.45, 0.88, 0.30, 0.92),
        ('blocks_raw._base_metrics.sqi.clipping_pct',  0.00, 0.8, 0.00, 2.0),
        # Organización real, no ruido blanco
        ('blocks_raw._base_metrics.df_hz.spectral_flatness',  0.10, 0.30, 0.07, 0.40),

        # =========================================================
        # ENERGÍA — ELÉCTRICO SIN MECÁNICO (CLAVE)
        # =========================================================
        ('blocks_bridged.energia.ene01',               0.062, 0.282, 0.04, 0.35),
        ('blocks_bridged.energia.ene_pct',             0.025, 0.16, 0.015, 0.20),

        # =========================================================
        # AMPLITUD — MICROVOLTIOS (CLAVE)
        # =========================================================
        ('blocks_bridged.amplitud.val',                0.042, 0.282, 0.025, 0.38),
        ('blocks_raw._base_metrics.amp_ptp_mv',        0.08, 0.65, 0.05, 0.80),

        # =========================================================
        # RR / DINÁMICA — BRADI-ORGANIZADO
        # =========================================================
        # Frecuencia típica de PEA organizada
        ('blocks_bridged.ritmo.lpm',                   25.0, 80.0, 10.0, 110.0),

        # 25–80 lpm ≈ 0.42–1.33 Hz (exacto)
        # tol_hi alineado con 110 lpm → 1.83 Hz
        ('blocks_bridged.df_hz.val',                   0.42, 1.33, 0.20, 1.83),

        # Regularidad extrema en contexto de bajo flujo
        ('blocks_bridged.ritmo.rr_cv',  0.00, 0.10, 0.00, 0.20),

        # Entropía baja: secuencia RR predecible
        ('blocks_bridged.ritmo.rr_cond_entropy_01',  0.04, 0.22, 0.04, 0.35),

        # Pocos RR cortos: no es taquicardia
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.00, 0.12, 0.00, 0.25),

        # =========================================================
        # ORGANIZACIÓN — “BONITO PERO MUERTO”
        # =========================================================
        ('blocks_bridged.organizacion.details.org01',  0.60, 0.92, 0.40, 0.95),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence',  0.60, 0.92, 0.40, 0.95),
        ('blocks_bridged.organizacion.details.morph_consistency_01',  0.65, 0.96, 0.50, 0.97),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max',  0.65, 0.96, 0.50, 0.97),

        # =========================================================
        # MORFOLOGÍA — PEA ORGANIZADA TÍPICA
        # =========================================================
        # QRS estrecho: origen supraventricular / escape organizado
        ('blocks_bridged.morfologia.details.qrs_width_ms',  85.0, 135.0, 80.0, 160.0),

        # QRS detectables aunque débiles (confianza media-alta)
        ('blocks_bridged.morfologia.details.qrs_confidence_adj',  0.60, 0.90, 0.45, 0.92),
    ],
}

def evaluate_pea_organized_aesp_v10(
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
