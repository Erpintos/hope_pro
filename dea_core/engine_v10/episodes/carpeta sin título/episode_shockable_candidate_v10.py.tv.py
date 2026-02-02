from __future__ import annotations
from typing import Dict, Any

from .episode_types_v10 import EpisodeResult
from .episode_utils_v10 import in_range


EP_NAME = "SHOCKABLE_CANDIDATE"

# Super-episodio: mantiene el sistema dentro del espacio VF / VFT / VT probable
# y bloquea falsos shockables (CPR, 50/60 Hz, lead-off, saturación).
CFG: Dict[str, Any] = {
    "policy": "ALLOW_SHOCK",   # no decide shock, solo habilita el espacio
    "min_hits": 9,
    "min_ratio_ok": 0.55,
    "rupture_max_rate": 0.50,

    # (path, central_lo, central_hi, tol_lo, tol_hi, rupture_rule, weight)
    "vars": [
        # -------- GATE --------
        ("blocks_bridged.sqi.score01",
            0.35, 0.85, 0.25, 0.95, ("LT", 0.20), 1.1),

        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",
            0.20, 0.75, 0.15, 0.85, ("LT", 0.10), 1.2),

        ("blocks_raw._base_metrics.sqi.clipping_pct",
            0.00, 0.025, 0.00, 0.05, ("GT", 0.065), 1.0),

        ("blocks_raw._base_metrics.df_hz.spectral_flatness",
            0.12, 0.55, 0.10, 0.65, ("GE", 0.70), 1.1),

        # -------- ENERGÍA / AMPLITUD --------
        ("energia.ene01",
            0.18, 0.85, 0.12, 0.95, ("LT", 0.08), 1.3),

        ("energia.ene_pct",
            0.02, 0.30, 0.015, 0.40, ("LT", 0.01), 1.1),

        ("amplitud.val",
            0.06, 1.20, 0.04, 1.50, ("LT", 0.03), 1.3),

        ("amp_ptp_mv",
            0.12, 3.50, 0.08, 4.50, ("GT", 5.50), 1.0),

        # -------- FRECUENCIA --------
        # VF/VFT/VT se apoyan fuerte en df_hz, no en lpm
        ("blocks_bridged.df_hz.val",
            2.0, 9.0, 1.5, 10.0, ("LT", 1.5), 1.4),

        ("blocks_bridged.twave.metrics.rr_short_frac",
            0.20, 0.75, 0.15, 0.85, ("GT", 0.90), 1.1),

        # -------- ORGANIZACIÓN / MORFO --------
        ("blocks_bridged.organizacion.details.org01",
            0.00, 0.35, 0.00, 0.45, ("GE", 0.55), 1.2),

        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",
            0.10, 0.90, 0.05, 0.92, ("GT", 0.95), 1.3),

        ("blocks_bridged.organizacion.details.morph_consistency_01",
            0.00, 0.50, 0.00, 0.50, ("GE", 0.60), 1.1),

        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",
            0.15, 0.65, 0.10, 0.65, ("GE", 0.70), 1.1),

        ("blocks_bridged.morfologia.details.qrs_confidence_adj",
            0.02, 0.50, 0.00, 0.50, ("GE", 0.60), 1.4),
    ],
}


def eval_episode(ctx: Dict[str, Any]) -> EpisodeResult:
    hits = 0
    ruptures = 0
    total = len(CFG["vars"])

    for path, clo, chi, tlo, thi, rupture, weight in CFG["vars"]:
        val = ctx.get(path, None)
        if val is None:
            continue

        if in_range(val, clo, chi) or in_range(val, tlo, thi):
            hits += weight

        if rupture:
            op, thr = rupture
            if (op == "LT" and val < thr) or (op == "GT" and val > thr) or (op == "GE" and val >= thr):
                ruptures += 1

    ratio_ok = hits / max(1.0, total)
    rupture_rate = ruptures / max(1.0, total)

    active = (
        ratio_ok >= CFG["min_ratio_ok"]
        and rupture_rate <= CFG["rupture_max_rate"]
    )

    return EpisodeResult(
        name=EP_NAME,
        active=active,
        policy=CFG["policy"],
        score=ratio_ok,
        debug={
            "hits": hits,
            "ratio_ok": ratio_ok,
            "rupture_rate": rupture_rate,
        },
    )