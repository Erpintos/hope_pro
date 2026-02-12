from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'AGONAL_ORGANIZED_RHYTHM_PSEUDO_PEA'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    "vars": [
        # =========================================================
        # GATE / CALIDAD — Señal agónica legible
        # =========================================================
        ('blocks_bridged.sqi.score01',                 0.582, 0.91, 0.40, 0.93),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio',   0.38, 0.86, 0.25, 0.88),
        ('blocks_raw._base_metrics.sqi.clipping_pct',  0.00, 1.4, 0.00, 3.2),
        # Señal organizada pero plana por hipoperfusión
        ('blocks_raw._base_metrics.df_hz.spectral_flatness',  0.11, 0.36, 0.09, 0.47),

        # =========================================================
        # ENERGÍA — Zona crítica de colapso
        # =========================================================
        # Más que PEA pura, insuficiente para perfusión efectiva
        ('blocks_bridged.energia.ene01',               0.172, 0.54, 0.11, 0.58),
        ('blocks_bridged.energia.ene_pct',             0.038, 0.195, 0.022, 0.225),

        # =========================================================
        # AMPLITUD — Microvoltaje agónico
        # =========================================================
        ('blocks_bridged.amplitud.val',                0.078, 0.355, 0.058, 0.385),
        ('blocks_raw._base_metrics.amp_ptp_mv',        0.145, 0.95, 0.095, 1.25),

        # =========================================================
        # RR / DINÁMICA — Escape agónico organizado
        # =========================================================
        # Pre-paro cardiorrespiratorio
        ('blocks_bridged.ritmo.lpm',                   22.0, 58.0, 15.0, 85.0),

        # 22–58 lpm ≈ 0.37–0.97 Hz
        # tol_hi anclado en 80 lpm → 1.33 Hz (sin paraguas)
        ('blocks_bridged.df_hz.val',                   0.37, 0.97, 0.25, 1.33),

        # Foco agónico aún mantiene cierta regularidad
        ('blocks_bridged.ritmo.rr_cv',  0.018, 0.118, 0.015, 0.195),

        # Degradación progresiva de la secuencia RR
        ('blocks_bridged.ritmo.rr_cond_entropy_01',  0.095, 0.355, 0.075, 0.465),

        # Algunos RR cortos pueden aparecer en agonía
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.048, 0.248, 0.038, 0.368),

        # =========================================================
        # ORGANIZACIÓN — Ritmo terminal aún estructurado
        # =========================================================
        # Todavía “se ve como ritmo”, pero es terminal
        ('blocks_bridged.organizacion.details.org01',  0.48, 0.82, 0.36, 0.87),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence',  0.38, 0.77, 0.26, 0.87),
        ('blocks_bridged.organizacion.details.morph_consistency_01',  0.57, 0.91, 0.47, 0.935),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max',  0.57, 0.91, 0.47, 0.935),

        # =========================================================
        # MORFOLOGÍA — Escape ventricular terminal
        # =========================================================
        # QRS anchos propios de agonía eléctrica
        ('blocks_bridged.morfologia.details.qrs_width_ms',  92.0, 170.0, 85.0, 220.0),

        # Detección inestable por bajo voltaje
        ('blocks_bridged.morfologia.details.qrs_confidence_adj',  0.42, 0.76, 0.32, 0.78),
    ],
}

def evaluate_pseudo_pea_agonico_v10(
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
