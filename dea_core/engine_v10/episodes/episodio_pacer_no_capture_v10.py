from __future__ import annotations
from typing import Any, Dict, List

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range

EP_NAME = 'PACER_NO_CAPTURE'

CFG: Dict[str, Any] = {
"policy": 'VETO_SHOCK',
    "vars": [
        # =========================================================
        # GATE / CALIDAD — Espiga visible, biología pobre
        # =========================================================
        ('blocks_bridged.sqi.score01',                 0.62, 0.93, 0.40, 0.95),
        ('blocks_raw._base_metrics.sqi.p_ecg_ratio',   0.22, 0.62, 0.10, 0.65),
        ('blocks_raw._base_metrics.sqi.clipping_pct',  0.00, 1.2, 0.00, 2.5),
        # Flatness elevada pero no ruido blanco puro (espigas periódicas)
        ('blocks_raw._base_metrics.df_hz.spectral_flatness',  0.25, 0.62, 0.20, 0.75),

        # =========================================================
        # ENERGÍA — Solo la espiga aporta señal
        # =========================================================
        ('blocks_bridged.energia.ene01',               0.12, 0.42, 0.05, 0.45),
        ('blocks_bridged.energia.ene_pct',             0.02, 0.135, 0.01, 0.15),

        # =========================================================
        # AMPLITUD — Ausencia de despolarización ventricular
        # =========================================================
        ('blocks_bridged.amplitud.val',                0.055, 0.275, 0.05, 0.40),
        ('blocks_raw._base_metrics.amp_ptp_mv',        0.11, 0.75, 0.10, 1.50),

        # =========================================================
        # RR / DINÁMICA — Metrónomo electrónico
        # =========================================================
        # Ritmo típico de marcapasos basal
        ('blocks_bridged.ritmo.lpm',                   60.0, 100.0, 30.0, 140.0),

        # 60–100 lpm => 1.00–1.67 Hz (alineación matemática exacta)
        # tol_hi alineado con 140 lpm => 2.33 Hz (sin paraguas)
        ('blocks_bridged.df_hz.val',                   1.00, 1.67, 0.50, 2.33),

        # Regularidad imposible para biología
        ('blocks_bridged.ritmo.rr_cv',  0.00, 0.045, 0.00, 0.12),

        # Entropía baja: secuencia RR dictada por reloj
        ('blocks_bridged.ritmo.rr_cond_entropy_01',  0.02, 0.19, 0.02, 0.35),

        # Detector marca spikes como eventos cortos
        ('blocks_bridged.twave.metrics.rr_short_frac', 0.28, 0.78, 0.20, 0.90),

        # =========================================================
        # ORGANIZACIÓN — Espectralmente pura, morfológicamente vacía
        # =========================================================
        ('blocks_bridged.organizacion.details.org01',  0.22, 0.65, 0.20, 0.85),
        ('blocks_bridged.organizacion.details.spectral.score_spec_coherence',  0.48, 0.96, 0.40, 0.98),
        ('blocks_bridged.organizacion.details.morph_consistency_01',  0.11, 0.38, 0.10, 0.60),
        ('blocks_bridged.organizacion.details.clusters.cluster_fracs__max',  0.22, 0.57, 0.20, 0.75),

        # =========================================================
        # MORFOLOGÍA — No-capture real
        # =========================================================
        # Confianza QRS en el suelo: espiga huérfana
        ('blocks_bridged.morfologia.details.qrs_confidence_adj',  0.02, 0.25, 0.00, 0.45),

        # Ancho irrelevante en no-capture: passthrough total
        ('blocks_bridged.morfologia.details.qrs_width_ms',  0.0, 999.0, 0.0, 999.0),
    ],
}

def evaluate_pacer_no_capture_v10(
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
