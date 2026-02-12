from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = "ATRIAL_FLUTTER_FIXED_2TO1_3TO1"

CFG: Dict[str, Any] = {
    "policy": "VETO_SHOCK",
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars": [
        # -------- GATE --------
        ('blocks_bridged.sqi.score01', 0.80, 0.96, 0.75, 0.97),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio', 0.68, 0.94, 0.58, 0.95),
        ('blocks_raw._base_metrics.sqi.clipping_pct', 0.0, 0.4, 0.0, 1.0),
        ('blocks_raw._base_metrics.df_hz.spectral_flatness', 0.04, 0.16, 0.04, 0.22),

        # -------- ENERGÍA --------
        # ↑ tol_lo ajustado para evitar VF fina
        ('blocks_bridged.energia.ene01', 0.30, 0.75, 0.28, 0.82),
        ('blocks_bridged.energia.ene_pct', 0.10, 0.35, 0.07, 0.42),

        # -------- AMPLITUD --------
        ('blocks_bridged.amplitud.val', 0.15, 1.00, 0.12, 1.40),
        ('blocks_raw._base_metrics.amp_ptp_mv', 0.5, 3.0, 0.4, 4.0),

        # -------- RITMO (FIXED 2:1 / 3:1) --------
        ('blocks_bridged.ritmo.lpm', 65.0, 115.0, 55.0, 130.0),
        # DF coherente con LPM (55–130 bpm ~ 0.9–2.2 Hz)
        ('blocks_bridged.df_hz.val', 1.0, 2.0, 0.85, 2.2),
        # Regularidad fuerte, pero no “perfecta”
        ('blocks_bridged.organizacion.details.rr_cv', 0.008, 0.040, 0.008, 0.070),
        # ↓ más periódico (flutter fijo)
        ('blocks_bridged.organizacion.details.rr_cond_entropy_01', 0.03, 0.15, 0.03, 0.22),
        # ↓ menos permisivo
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.0, 0.05, 0.0, 0.08),

        # -------- ORGANIZACIÓN --------
        ('blocks_bridged.organizacion.details.org01', 0.86, 0.97, 0.78, 0.98),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence', 0.82, 0.98, 0.72, 0.99),
        ('blocks_bridged.organizacion.details.morph_consistency_01', 0.84, 0.97, 0.74, 0.98),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max', 0.80, 0.96, 0.70, 0.98),

        # -------- MORFOLOGÍA --------
        # QRS estrecho = muro anti-VT
        ('blocks_bridged.morfologia.details.qrs_width_ms', 60.0, 110.0, 55.0, 125.0),
        ('blocks_bridged.morfologia.details.qrs_confidence_adj', 0.70, 0.93, 0.60, 0.95),
    ],
}

def evaluate_atrial_flutter_fixed_2to1_3to1_v10(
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
