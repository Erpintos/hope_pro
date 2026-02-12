from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range


EP_NAME = 'AIVR_OR_SLOW_VT'

CFG: Dict[str, Any] = {
    "policy": 'VETO_SHOCK',
    # (path, central_lo, central_hi, tol_lo, tol_hi)
    "vars":[
        # -------- GATE --------
        ("blocks_bridged.sqi.score01",                         0.55, 0.95, 0.40, 0.98),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",           0.20, 0.70, 0.10, 0.80),
        ("blocks_raw._base_metrics.sqi.clipping_pct",          0.00, 1.5, 0.00, 3.0),
        # AIVR/VT lenta: más "tonal/organizado" que VF -> flatness más baja/moderada
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",   0.06, 0.30, 0.06, 0.45),

        # -------- ENE --------
        # Energía baja-media (no VF), pero no "cero" como asistolia
        ("blocks_bridged.energia.ene01",                       0.10, 0.45, 0.06, 0.60),
        ("blocks_bridged.energia.ene_pct",                     0.03, 0.18, 0.02, 0.25),

        # -------- AMP --------
        # QRS ventriculares lentos: amplitud presente (no isoeléctrica)
        ("blocks_bridged.amplitud.val",                        0.10, 1.20, 0.06, 1.50),
        ("blocks_raw._base_metrics.amp_ptp_mv",                0.30, 3.50, 0.20, 4.50),

        # -------- RR --------
        # AIVR / VT lenta suele vivir ~40-110 lpm (veto: no shock)
        ("blocks_bridged.ritmo.lpm",                           45.0, 110.0, 30.0, 130.0),
        # coherente con LPM (Hz * 60)
        ("blocks_bridged.df_hz.val",                           0.75, 1.83, 0.50, 2.20),
        # Regularidad moderada (más regular que VF, menos que VT organizada)
        ("blocks_bridged.ritmo.rr_cv",                         0.05, 0.25, 0.03, 0.35),
        ("blocks_bridged.ritmo.rr_cond_entropy_01",            0.10, 0.45, 0.08, 0.60),
        ("blocks_bridged.twave.metrics.rr_short_frac",         0.00, 0.20, 0.00, 0.35),

        # -------- ORG --------
        # Organización moderada (no caos), pero no tan alta como VT monomórfica rápida
        ("blocks_bridged.organizacion.details.org01",          0.35, 0.80, 0.25, 0.90),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",  0.35, 0.85, 0.25, 0.95),
        ("blocks_bridged.organizacion.details.morph_consistency_01",  0.30, 0.85, 0.20, 0.95),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",  0.35, 0.90, 0.25, 0.95),

        # -------- MORFO --------
        # Origen ventricular: QRS ancho, con confianza razonable (no 0)
        ("blocks_bridged.morfologia.details.qrs_width_ms",      120.0, 220.0, 110.0, 260.0),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", 0.35, 0.90, 0.25, 0.95),
    ],
}

def evaluate_aivr_vt_lenta_v10(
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
