from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = "NSVT_SHORT_RUNS"

CFG: Dict[str, Any] = {
"policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # =========================================================
        # GATE / CALIDAD — Higiene fisiológica
        # Señal suficientemente limpia para confiar en la morfología
        # =========================================================
        ('blocks_bridged.sqi.score01',                 0.68, 0.93, 0.48, 0.96),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio',   0.48, 0.86, 0.38, 0.90),
        ('blocks_raw._base_metrics.sqi.clipping_pct',  0.00, 1.5, 0.00, 3.5),
        ('blocks_raw._base_metrics.df_hz.spectral_flatness',  0.08, 0.30, 0.08, 0.42),

        # =========================================================
        # ENERGÍA — Racha taquicárdica corta
        # Energía media-alta con caída en entrada/salida
        # =========================================================
        ('blocks_bridged.energia.ene01',               0.40, 0.90, 0.28, 0.95),
        ('blocks_bridged.energia.ene_pct',             0.10, 0.38, 0.07, 0.45),

        # =========================================================
        # AMPLITUD — Ectopia ventricular plausible
        # =========================================================
        ('blocks_bridged.amplitud.val',                0.20, 1.50, 0.14, 1.80),
        ('blocks_raw._base_metrics.amp_ptp_mv',        0.50, 4.20, 0.40, 5.80),

        # =========================================================
        # RITMO / FRECUENCIA — Firma NSVT corta
        # 150–220 lpm  <=>  2.53–3.67 Hz (coherencia matemática)
        # =========================================================
        ('blocks_bridged.ritmo.lpm',                 152.0, 218.0, 120.0, 240.0),
        ('blocks_bridged.df_hz.val',                   2.53, 3.67, 2.00, 4.00),

        # =========================================================
        # REGULARIDAD — Firma dinámica de salva
        # Irregularidad moderada por inicio/fin de racha
        # =========================================================
        ('blocks_bridged.ritmo.rr_cv',  0.06, 0.20, 0.05, 0.30),
        # valores intermedios por mezcla de ritmos (transición)
        ('blocks_bridged.ritmo.rr_cond_entropy_01',  0.18, 0.52, 0.15, 0.65),
        # presentes en salvas de TV
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.08, 0.28, 0.06, 0.40),

        # =========================================================
        # ORGANIZACIÓN — Intermedia (no TV sostenida)
        # =========================================================
        ('blocks_bridged.organizacion.details.org01',  0.40, 0.82, 0.30, 0.90),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence',  0.40, 0.82, 0.30, 0.92),
        ('blocks_bridged.organizacion.details.morph_consistency_01',  0.40, 0.90, 0.30, 0.92),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max',  0.48, 0.85, 0.35, 0.92),

        # =========================================================
        # MORFOLOGÍA — Muro ventricular reforzado
        # Evita SVT aberrante leve (110–120 ms)
        # =========================================================
        ('blocks_bridged.morfologia.details.qrs_width_ms',  132.0, 235.0, 120.0, 260.0),
        # QRS de TV suelen ser detectables pero no perfectos en salvas cortas
        ('blocks_bridged.morfologia.details.qrs_confidence_adj',  0.50, 0.86, 0.40, 0.90),
    ],
}

def evaluate_nsvt_short_runs_v10(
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
