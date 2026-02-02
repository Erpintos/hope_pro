from __future__ import annotations
from typing import Any, Dict, List, Tuple

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range, clip01

EP_NAME = "NO_SHOCKABLE_CANDIDATE"

CFG = {
    # Estado por defecto / veto: nadie puede disparar shock sin salir explícitamente de aquí
    "policy": "NEUTRAL",

    # En este “episodio” casi todo es permissive; se marca por defecto salvo rupturas duras
    "min_hits": 8,
    "min_ratio_ok": 0.30,      # muy bajo: no queremos “fallar” por no tener datos
    "rupture_max_rate": 0.80,  # permissive

    # Reglas duras de bloqueo (NO SHOCK)
    "hard_no_ecg_ratio": 0.10,     # <0.10 sostenido -> artefacto/lead-off probable
    "hard_clip_block": 0.10,       # >10% -> bloqueo decisiones
    "hard_flat_noise": 0.85,       # >0.85 sostenido -> ruido/EMG/lead-off
    "hard_ene_disconnect": 0.02,   # <0.02 -> desconexión/asístole funcional

    # Señales “no autorizan shock” (solo flags)
    "rr_short_high": 0.35,         # alto -> doble conteo/artefacto plausible

    # Condición necesaria (no suficiente) para romper veto hacia shockable candidato
    "shock_df_lo": 3.5,            # df_hz >= 3.5 + ENE>0 (persistente) -> evaluar VF/VT
    "shock_ene_min": 0.05,

    # Salidas explícitas (ejemplos): estos flags NO confirman, solo piden evaluación superior
    "vt_lpm_lo": 140.0,
    "vt_qrs_wide_lo": 150.0,
    "vt_rrcv_hi": 0.08,

    # ROSC / no-shockable por recuperación
    "rosc_ene_lo": 0.35,
    "rosc_amp_lo": 0.35,
    "rosc_org_lo": 0.55,

    # PEA organizada (anti-error vital)
    "pea_org_lo": 0.55,
    "pea_ene_hi": 0.35,

    # (path, central_lo, central_hi, tol_lo, tol_hi, rupture_rule, weight)
    # Aquí “central” = rango amplio permisivo (no decide), y “rupture” = bloqueos duros
    "vars": [
        ("blocks_bridged.sqi.score01",
            0.20, 0.98, 0.00, 0.98, ("LT", 0.00), 0.6),

        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",
            0.05, 0.95, 0.00, 0.95, ("LT", 0.10), 1.2),

        ("blocks_raw._base_metrics.sqi.clipping_pct",
            0.00, 0.050, 0.00, 0.10, ("GT", 0.10), 1.3),

        ("blocks_raw._base_metrics.df_hz.spectral_flatness",
            0.08, 0.85, 0.00, 0.95, ("GT", 0.85), 1.2),

        ("blocks_bridged.energia.ene01",
            0.02, 0.85, 0.00, 0.95, ("LT", 0.02), 1.6),

        ("blocks_bridged.energia.ene_pct",
            0.00, 0.45, 0.00, 0.60, ("LT", 0.001), 0.8),

        ("blocks_bridged.amplitud.val",
            0.01, 2.50, 0.00, 3.50, ("LT", 0.005), 0.8),

        ("blocks_raw._base_metrics.amp_ptp_mv",
            0.03, 8.00, 0.00, 12.0, ("GT", 12.0), 0.7),

        ("blocks_bridged.ritmo.lpm",
            0.0, 220.0, 0.0, 260.0, ("GT", 260.0), 0.4),

        ("blocks_bridged.df_hz.val",
            0.0, 9.0, 0.0, 10.0, ("GT", 10.0), 0.8),

        ("blocks_bridged.organizacion.details.rr_cv",
            0.00, 0.45, 0.00, 0.70, ("GT", 0.70), 0.5),

        ("blocks_bridged.organizacion.details.rr_cond_entropy_01",
            0.02, 0.85, 0.00, 0.95, ("GT", 0.95), 0.5),

        ("blocks_bridged.twave.metrics.rr_short_frac",
            0.00, 0.80, 0.00, 0.95, ("GT", 0.95), 0.6),

        ("blocks_bridged.organizacion.details.org01",
            0.00, 0.95, 0.00, 0.99, ("GT", 0.99), 0.5),

        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",
            0.05, 0.98, 0.00, 0.99, ("GT", 0.99), 0.5),

        ("blocks_bridged.organizacion.details.morph_consistency_01",
            0.00, 0.95, 0.00, 0.99, ("GT", 0.99), 0.4),

        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",
            0.10, 0.98, 0.00, 0.99, ("GT", 0.99), 0.4),

        ("blocks_bridged.morfologia.details.qrs_confidence_adj",
            0.00, 0.95, 0.00, 0.99, ("GT", 0.99), 0.6),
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


def evaluate_no_shockable_candidate_v10(blocks_raw: Dict[str, Any],
                                        blocks_bridged: Dict[str, Any]) -> EpisodeResult:
    """
    Estado-veto: entra por defecto.
    Solo se sale si hay evidencia POSITIVA de shockabilidad (VF/VT) y NO hay explicación no-shockable plausible.
    """
    ctx = {"blocks_raw": blocks_raw, "blocks_bridged": blocks_bridged}

    var_evals: List[VarEval] = []
    explain: List[str] = []
    rupture_flags: List[str] = []

    w_sum = w_ok = rupture_w = 0.0
    hits = avail = 0

    for (path, c_lo, c_hi, t_lo, t_hi, rup_rule, w) in CFG["vars"]:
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

    # --- Señales clave ---
    p_ecg = get_path(ctx, "blocks_raw._base_metrics.sqi.p_ecg_ratio")
    clip = get_path(ctx, "blocks_raw._base_metrics.sqi.clipping_pct")
    flat = get_path(ctx, "blocks_raw._base_metrics.df_hz.spectral_flatness")

    ene01 = get_path(ctx, "blocks_bridged.energia.ene01")
    enep = get_path(ctx, "blocks_bridged.energia.ene_pct")
    amp = get_path(ctx, "blocks_bridged.amplitud.val")

    lpm = get_path(ctx, "blocks_bridged.ritmo.lpm")
    df = get_path(ctx, "blocks_bridged.df_hz.val")

    rr_short = get_path(ctx, "blocks_bridged.twave.metrics.rr_short_frac")
    rr_cv = get_path(ctx, "blocks_bridged.organizacion.details.rr_cv")
    ent = get_path(ctx, "blocks_bridged.organizacion.details.rr_cond_entropy_01")

    org01 = get_path(ctx, "blocks_bridged.organizacion.details.org01")
    coh = get_path(ctx, "blocks_bridged.organizacion.details.spectral.score_spec_coherence")

    qrs_ms = get_path(ctx, "blocks_bridged.morfologia.details.qrs_width_ms")
    qrs_conf = get_path(ctx, "blocks_bridged.morfologia.details.qrs_confidence_adj")

    # --- Bloqueos duros (NO SHOCK) ---
    hard_no_ecg = (p_ecg is not None and p_ecg < CFG["hard_no_ecg_ratio"])
    hard_clip = (clip is not None and clip > CFG["hard_clip_block"])
    hard_noise = (flat is not None and flat > CFG["hard_flat_noise"])
    hard_disconnect = (ene01 is not None and ene01 < CFG["hard_ene_disconnect"]) or (enep is not None and enep < 0.001)

    # --- Explicaciones no-shockable plausibles (flags) ---
    double_count_like = (rr_short is not None and rr_short >= CFG["rr_short_high"])
    pea_organized_like = (
        (org01 is not None and org01 >= CFG["pea_org_lo"]) and
        (coh is not None and coh >= CFG["pea_org_lo"]) and
        (ene01 is not None and ene01 <= CFG["pea_ene_hi"])
    )
    rosc_like = (
        (ene01 is not None and ene01 >= CFG["rosc_ene_lo"]) and
        (amp is not None and amp >= CFG["rosc_amp_lo"]) and
        (org01 is not None and org01 >= CFG["rosc_org_lo"])
    )

    # --- Evidencia necesaria (no suficiente) de shockabilidad ---
    shock_spectral_gate = (df is not None and df >= CFG["shock_df_lo"]) and (ene01 is not None and ene01 >= CFG["shock_ene_min"])

    vt_candidate_gate = (
        (lpm is not None and lpm >= CFG["vt_lpm_lo"]) and
        (qrs_ms is not None and qrs_ms >= CFG["vt_qrs_wide_lo"]) and
        (rr_cv is not None and rr_cv <= CFG["vt_rrcv_hi"]) and
        (ene01 is not None and ene01 >= CFG["shock_ene_min"])
    )

    # --- Lógica del estado ---
    # Se mantiene “NO shockable candidate” salvo que haya gates de shockabilidad y NO haya explicación no-shockable plausible.
    plausible_non_shockable_explanation = (
        hard_no_ecg or hard_clip or hard_noise or hard_disconnect or
        double_count_like or pea_organized_like or rosc_like
    )

    request_exit_to_shock_eval = (
        (shock_spectral_gate or vt_candidate_gate) and
        not plausible_non_shockable_explanation
    )

    # Match: este estado se marca por defecto; required_metrics_ok = True si estamos “dentro”
    in_no_shockable_state = not request_exit_to_shock_eval

    # Score: alto cuando hay razones para veto; bajo cuando hay gate de shockability limpio
    score = 0.35 + 0.35 * ratio_ok
    score += 0.20 * (1.0 if plausible_non_shockable_explanation else 0.0)
    score -= 0.35 * (1.0 if request_exit_to_shock_eval else 0.0)
    match_score = clip01(score)

    # Flags / explicación
    explain.append(
        "Estado-veto transversal: NO diagnostica ritmo. Se entra por defecto y solo se sale con evidencia positiva "
        "de shockabilidad (ENE real + firma espectral/VT) y sin explicación no-shockable plausible."
    )

    if hard_disconnect:
        rupture_flags.append("BLOCK:DISCONNECT_OR_ASYSTOLE_ENE<0.02")
    if hard_no_ecg:
        rupture_flags.append("BLOCK:LOW_P_ECG_RATIO")
    if hard_clip:
        rupture_flags.append("BLOCK:CLIPPING>10%")
    if hard_noise:
        rupture_flags.append("BLOCK:FLATNESS>0.85")
    if double_count_like:
        rupture_flags.append("BLOCK:DOUBLE_COUNT_LIKE")
    if pea_organized_like:
        rupture_flags.append("BLOCK:PEA_ORGANIZED_LIKE")
    if rosc_like:
        rupture_flags.append("BLOCK:ROSC_LIKE")

    if shock_spectral_gate:
        rupture_flags.append("EXIT_CANDIDATE:SHOCK_SPECTRAL_GATE")
    if vt_candidate_gate:
        rupture_flags.append("EXIT_CANDIDATE:VT_GATE")

    # Regla temporal (en ladder / brain): exigir persistencia 2–3 ventanas para salida
    rupture_flags.append("RULE:REQUIRE_PERSISTENCE_2_3_WINDOWS_FOR_EXIT")

    if request_exit_to_shock_eval:
        explain.append(
            "Salida candidata: df_hz>=3.5 con ENE>0 (y/o VT gate) sin explicaciones no-shockable. "
            "Elevar a evaluador shockable (VF/VT) con persistencia temporal."
        )
    else:
        explain.append(
            "Se mantiene veto: la ausencia de evidencia de shockabilidad es evidencia de NO shock. "
            "Si existe explicación no-shockable plausible → NO SHOCK."
        )

    return EpisodeResult(
        name=EP_NAME,
        match_score=match_score,
        policy=CFG["policy"],
        required_metrics_ok=in_no_shockable_state,
        rupture_flags=rupture_flags[:10],
        rupture_rate=clip01(rupture_rate),
        explain=explain[:2],
        var_evals=var_evals,
    )
