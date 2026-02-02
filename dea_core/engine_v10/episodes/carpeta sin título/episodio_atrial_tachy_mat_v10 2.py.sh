from __future__ import annotations
from typing import Any, Dict, List, Tuple

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range, clip01

EP_NAME = "ATRIAL_TACHY_OR_MAT"

CFG = {
    # Este episodio sí es clínico, pero “soft”: no hay P-wave real.
    # Ajusta el string a los enums reales del motor si aplica.
    "policy": "NEUTRAL",

    # Requisitos mínimos
    "min_hits": 10,
    "min_ratio_ok": 0.62,

    # Si hay muchas rupturas fuertes, no intentes etiquetar AT/MAT
    "rupture_max_rate": 0.30,

    # Umbrales clave
    "tachy_lpm_central": (120.0, 180.0),
    "tachy_lpm_tol": (100.0, 220.0),
    "narrow_qrs_ms_max_tol": 140.0,

    # Variables comunes (gate + energía + amp + RR + morfo)
    # (path, central_lo, central_hi, tol_lo, tol_hi, rupture_rule, weight)
    "vars_common": [
        # -------- GATE / CALIDAD --------
        ("blocks_bridged.sqi.score01",
            0.65, 0.95, 0.50, 0.95, ("LT", 0.40), 1.3),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",
            0.55, 0.90, 0.40, 0.90, ("LT", 0.30), 1.2),
        ("blocks_raw._base_metrics.sqi.clipping_pct",
            0.00, 0.010, 0.00, 0.025, ("GT", 0.050), 1.0),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",
            0.08, 0.30, 0.08, 0.45, ("GT", 0.60), 1.0),

        # -------- ENERGÍA --------
        ("blocks_bridged.energia.ene01",
            0.45, 0.85, 0.30, 0.85, ("LT", 0.20), 1.1),
        ("blocks_bridged.energia.ene_pct",
            0.12, 0.40, 0.08, 0.40, ("LT", 0.06), 1.0),

        # -------- AMPLITUD --------
        ("blocks_bridged.amplitud.val",
            0.20, 1.20, 0.12, 1.20, ("LT", 0.08), 1.1),
        ("blocks_raw._base_metrics.amp_ptp_mv",
            0.40, 2.80, 0.40, 3.50, ("GT", 4.50), 1.0),

        # -------- RR / FRECUENCIA --------
        ("blocks_bridged.ritmo.lpm",
            120.0, 180.0, 100.0, 220.0, ("GT", 240.0), 1.3),
        ("blocks_bridged.df_hz.val",
            2.0, 3.5, 2.0, 4.0, ("GT", 4.5), 1.0),

        # -------- MORFOLOGÍA --------
        ("blocks_bridged.morfologia.details.qrs_width_ms",
            80.0, 120.0, 80.0, 140.0, ("GT", 160.0), 1.2),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",
            0.60, 0.92, 0.45, 0.92, ("LT", 0.30), 1.1),
    ],

    # Variables discriminantes AT vs MAT (dos perfiles)
    # (path, AT: (c_lo,c_hi,t_lo,t_hi, rupture_rule, w), MAT: (...))
    "vars_discriminant": [
        # RR irregularidad / entropía: AT más “moderado”; MAT más irregular
        ("blocks_bridged.organizacion.details.rr_cv",
            (0.05, 0.15, 0.05, 0.45, ("GT", 0.55), 1.4),
            (0.15, 0.35, 0.15, 0.45, ("GT", 0.55), 1.4)),
        ("blocks_bridged.organizacion.details.rr_cond_entropy_01",
            (0.10, 0.35, 0.10, 0.70, ("GT", 0.80), 1.3),
            (0.30, 0.60, 0.30, 0.70, ("GT", 0.80), 1.3)),

        ("blocks_bridged.twave.metrics.rr_short_frac",
            (0.05, 0.25, 0.05, 0.40, ("GT", 0.55), 1.0),
            (0.05, 0.25, 0.05, 0.40, ("GT", 0.55), 1.0)),

        # Organización / coherencia / clusters:
        # AT suele mantener más coherencia; MAT baja pero no “caos FA”.
        ("blocks_bridged.organizacion.details.org01",
            (0.55, 0.80, 0.25, 0.80, ("LT", 0.20), 1.2),
            (0.35, 0.65, 0.25, 0.65, ("LT", 0.20), 1.2)),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",
            (0.50, 0.80, 0.25, 0.80, ("LT", 0.20), 1.1),
            (0.35, 0.65, 0.25, 0.65, ("LT", 0.20), 1.1)),
        ("blocks_bridged.organizacion.details.morph_consistency_01",
            (0.60, 0.90, 0.25, 0.90, ("LT", 0.20), 1.2),
            (0.30, 0.65, 0.25, 0.65, ("LT", 0.20), 1.2)),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",
            (0.60, 0.90, 0.25, 0.90, ("LT", 0.20), 1.1),
            (0.35, 0.65, 0.25, 0.65, ("LT", 0.20), 1.1)),
    ],
}

def _rupture(v: float, rule, ctx: Dict[str, Any]) -> bool:
    op, thr = rule
    if v is None:
        return False

    if op == "LT":
        return v < float(thr)
    if op == "GT":
        return v > float(thr)
    if op == "GE":
        return v >= float(thr)
    return False


def _eval_one(path: str,
              v: float,
              c_lo: float, c_hi: float,
              t_lo: float, t_hi: float,
              rup_rule,
              w: float,
              ctx: Dict[str, Any],
              var_evals: List[VarEval],
              rupture_flags: List[str]) -> Tuple[float, float, bool, bool]:
    """
    Devuelve: (w_sum, w_ok, is_rupture, is_hit)
    """
    if v is None:
        var_evals.append(VarEval(path, None, "MISSING", w))
        return 0.0, 0.0, False, False

    w_sum = w
    if _rupture(v, rup_rule, ctx):
        rupture_flags.append(f"RUPTURE:{path}")
        var_evals.append(VarEval(path, v, "RUPTURE", w))
        return w_sum, 0.0, True, False

    if in_range(v, c_lo, c_hi):
        var_evals.append(VarEval(path, v, "CENTRAL", w))
        return w_sum, w, False, True

    if in_range(v, t_lo, t_hi):
        var_evals.append(VarEval(path, v, "TOL_OK", w))
        return w_sum, w, False, True

    var_evals.append(VarEval(path, v, "OUT", w))
    return w_sum, 0.0, False, False


def evaluate_atrial_tachy_or_mat_v10(blocks_raw: Dict[str, Any],
                                     blocks_bridged: Dict[str, Any]) -> EpisodeResult:
    ctx = {"blocks_raw": blocks_raw, "blocks_bridged": blocks_bridged}

    var_evals: List[VarEval] = []
    explain: List[str] = []
    rupture_flags: List[str] = []

    # --- 1) COMMON: gate + taquicardia + QRS estrecho + señal plausible ---
    w_sum = w_ok = rupture_w = 0.0
    hits = avail = 0

    for (path, c_lo, c_hi, t_lo, t_hi, rup_rule, w) in CFG["vars_common"]:
        v = get_path(ctx, path)
        if v is None:
            var_evals.append(VarEval(path, None, "MISSING", w))
            continue

        avail += 1
        ws, wok, is_rup, is_hit = _eval_one(path, v, c_lo, c_hi, t_lo, t_hi, rup_rule, w,
                                            ctx, var_evals, rupture_flags)
        w_sum += ws
        w_ok += wok
        if is_rup:
            rupture_w += w
        if is_hit:
            hits += 1

    ratio_ok = 0.0 if w_sum == 0 else w_ok / w_sum
    rupture_rate = 0.0 if w_sum == 0 else rupture_w / w_sum

    # Gate de taquicardia (por si alguien “pasa” por tolerancia)
    lpm = get_path(ctx, "blocks_bridged.ritmo.lpm")
    is_tachy_like = False
    if lpm is not None:
        is_tachy_like = in_range(lpm, *CFG["tachy_lpm_central"]) or in_range(lpm, *CFG["tachy_lpm_tol"])

    # --- 2) DISCRIMINACIÓN AT vs MAT (solo si common está OK) ---
    w_sum_at = w_ok_at = 0.0
    w_sum_mat = w_ok_mat = 0.0
    disc_avail = 0

    for (path, at_pack, mat_pack) in CFG["vars_discriminant"]:
        v = get_path(ctx, path)
        if v is None:
            # un solo VarEval “MISSING” ya lo registramos como común si coincidiera,
            # pero aquí puede ser exclusivo → lo dejamos registrado para trazabilidad.
            var_evals.append(VarEval(path, None, "MISSING", max(at_pack[-1], mat_pack[-1])))
            continue

        disc_avail += 1

        (c_lo, c_hi, t_lo, t_hi, rup_rule, w) = at_pack
        ws, wok, is_rup, _ = _eval_one(f"{path}::AT_PROFILE", v, c_lo, c_hi, t_lo, t_hi, rup_rule, w,
                                       ctx, var_evals, rupture_flags)
        w_sum_at += ws
        w_ok_at += wok
        if is_rup:
            # si rompe por AF / caos, ya nos vale como ruptura global
            rupture_w += w

        (c_lo, c_hi, t_lo, t_hi, rup_rule, w) = mat_pack
        ws, wok, is_rup, _ = _eval_one(f"{path}::MAT_PROFILE", v, c_lo, c_hi, t_lo, t_hi, rup_rule, w,
                                       ctx, var_evals, rupture_flags)
        w_sum_mat += ws
        w_ok_mat += wok
        if is_rup:
            rupture_w += w

    score_at = 0.0 if w_sum_at == 0 else w_ok_at / w_sum_at
    score_mat = 0.0 if w_sum_mat == 0 else w_ok_mat / w_sum_mat

    # --- 3) Decisión “soft” del subtipo ---
    subtype = "AT_OR_MAT"
    if score_at >= score_mat + 0.08:
        subtype = "AT"
    elif score_mat >= score_at + 0.08:
        subtype = "MAT"

    # --- 4) Condición de “match” del episodio ---
    possible_at_or_mat = (
        is_tachy_like and
        avail >= CFG["min_hits"] and
        ratio_ok >= CFG["min_ratio_ok"] and
        rupture_rate <= CFG["rupture_max_rate"]
    )

    # Match score: prioriza common (calidad + taquicardia + QRS estrecho) y añade discriminación suavemente
    disc = 0.5 * (score_at + score_mat)  # “hay estructura compatible con alguno”
    match_score = clip01(0.75 * ratio_ok + 0.25 * disc)

    if possible_at_or_mat:
        if subtype == "AT":
            explain.append(
                "Taquicardia de QRS estrecho con señal razonable. "
                "Irregularidad/entropía moderadas y coherencia relativamente preservada → patrón más compatible con AT (soft)."
            )
        elif subtype == "MAT":
            explain.append(
                "Taquicardia de QRS estrecho con señal razonable. "
                "RR más irregular (rr_cv/entropía más altos) pero aún con estructura de clusters → patrón más compatible con MAT (soft)."
            )
        else:
            explain.append(
                "Taquicardia de QRS estrecho con señal razonable. "
                "Métricas compatibles con AT/MAT pero sin separación clara (soft)."
            )

        # “Rupturas” explícitas a episodios vecinos (lo mismo que tus notas)
        explain.append(
            "Rupturas típicas: hacia FA si rr_cv>0.55 y/o entropía>0.80 con pérdida de clusters; "
            "hacia TSV si RR se regulariza mucho con coherencia alta; "
            "hacia VT si QRS ancho sostenido."
        )

    # Nombre final: EP fijo, subtype va en explain; si prefieres, puedes codificar en name.
    return EpisodeResult(
        name=EP_NAME,
        match_score=match_score,
        policy=CFG["policy"],
        required_metrics_ok=possible_at_or_mat,
        rupture_flags=rupture_flags[:6],
        rupture_rate=clip01(rupture_rate),
        explain=explain[:2],
        var_evals=var_evals,
    )