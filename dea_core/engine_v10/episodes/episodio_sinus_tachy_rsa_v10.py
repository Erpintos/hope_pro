from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "SINUS_TACHY_RSA"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE / CALIDAD (4 Hits) --------
        ("blocks_bridged.sqi.score01",                 0.72, 0.96, 0.60, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",   0.65, 0.92, 0.50, 0.95),
        ("blocks_raw._base_metrics.sqi.clipping_pct",  0.00, 0.8, 0.00, 2.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",  0.10, 0.30, 0.08, 0.40),

        # -------- ENERGÍA — Ritmo perfundido (2 Hits) --------
        ("blocks_bridged.energia.ene01",               0.60, 0.90, 0.45, 0.92),
        ("blocks_bridged.energia.ene_pct",             0.16, 0.42, 0.12, 0.48),

        # -------- AMPLITUD (2 Hits) --------
        ("blocks_bridged.amplitud.val",                0.25, 1.15, 0.15, 1.30),
        ("blocks_raw._base_metrics.amp_ptp_mv",        0.50, 3.00, 0.35, 3.80),

        # -------- RR / DINÁMICA — Taquicardia sinusal con RSA (5 Hits) --------
        ("blocks_bridged.ritmo.lpm",                   100.0, 150.0, 90.0, 160.0),
        # 100–150 lpm ↔ 1.67–2.50 Hz (alineación matemática)
        ("blocks_bridged.df_hz.val",                   1.67, 2.50, 1.50, 2.67),

        # RSA = variabilidad biológica (no metronómica)
        ("blocks_bridged.ritmo.rr_cv",  0.08, 0.22, 0.06, 0.30),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",  0.25, 0.55, 0.20, 0.65),
        ("blocks_bridged.twave.metrics.rr_short_frac", 0.00, 0.10, 0.00, 0.18),

        # -------- ORGANIZACIÓN — Sinusal modulada (4 Hits) --------
        # Organización alta pero no rígida (RSA reduce coherencia)
        ("blocks_bridged.organizacion.details.org01",  0.60, 0.85, 0.45, 0.90),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.55, 0.85, 0.40, 0.90),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.75, 0.96, 0.60, 0.97),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.75, 0.96, 0.60, 0.97),

        # -------- MORFOLOGÍA — Muro SVT estrecho (2 Hits) --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",  75.0, 110.0, 70.0, 125.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",  0.75, 0.96, 0.60, 0.97),
    ],
}

def evaluate_sinus_tachy_rsa_v10(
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
