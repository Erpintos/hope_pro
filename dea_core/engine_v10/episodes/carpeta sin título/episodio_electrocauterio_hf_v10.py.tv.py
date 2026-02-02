from __future__ import annotations
from typing import Any, Dict, List, Tuple

from .episode_types_v10 import EpisodeResult, VarEval
from .episode_utils_v10 import get_path, in_range, clip01


EP_NAME = "ELECTROCAUTERY_HF_INTERFERENCE"
# Electrocauterio / HF quirófano = NEUTRAL (no ritmo, no decisión clínica)
# Función: marcar “no interpretable” por HF y proteger decisiones aguas abajo.
CFG = {
    "policy": "NEUTRAL",

    "min_hits": 8,
    "min_ratio_ok": 0.58,

    # Aquí aceptamos más “rupturas” porque HF por definición rompe métricas fisiológicas,
    # pero si se va a saturación dura, lo marcamos como artefacto extremo.
    "rupture_max_rate": 0.45,

    # (path, central_lo, central_hi, tol_lo, tol_hi, rupture_rule, weight)
    "vars": [
        # -------- GATE / CALIDAD (HF => SQI bajo, ECG ratio bajo) --------
        ("blocks_bridged.sqi.score01",
            0.05, 0.55, 0.05, 0.70, ("HF_EXIT_SQI", None), 1.2),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio",
            0.05, 0.35, 0.05, 0.50, ("HF_EXIT_ECG_RATIO", None), 1.2),

        ("blocks_raw._base_metrics.sqi.clipping_pct",
            0.00, 0.025, 0.00, 0.050, ("SAT_RUPTURE", None), 1.0),

        # Flatness alta = espectro ancho (HF). Si baja mucho, vuelve “cardíaco”.
        ("blocks_raw._base_metrics.df_hz.spectral_flatness",
            0.35, 0.80, 0.25, 0.80, ("HF_EXIT_FLATNESS", None), 1.4),

        # -------- ENERGÍA --------
        ("blocks_bridged.energia.ene01",
            0.70, 0.99, 0.60, 0.99, ("HF_EXIT_ENE", None), 1.2),

        # En HF, ene_pct tiende a ser baja (ECG “no domina”).
        ("blocks_bridged.energia.ene_pct",
            0.02, 0.15, 0.02, 0.25, ("HF_EXIT_ENE_PCT", None), 0.9),

        # -------- AMPLITUD (muy variable en HF) --------
        ("blocks_bridged.amplitud.val",
            0.40, 2.50, 0.25, 2.50, ("LEADOFF_SUSPECT", None), 0.7),
        ("blocks_raw._base_metrics.amp_ptp_mv",
            1.5, 8.0, 1.5, 10.0, ("SAT_AMP_RUPTURE", None), 0.8),

        # -------- DETECTOR “se vuelve loco” --------
        ("blocks_bridged.twave.metrics.rr_short_frac",
            0.30, 0.85, 0.30, 0.92, ("GT", 0.95), 1.3),

        # -------- ORGANIZACIÓN (baja, puede subir algo si HF casi periódico) --------
        ("blocks_bridged.organizacion.details.org01",
            0.00, 0.30, 0.00, 0.45, ("HF_EXIT_ORG01", None), 1.1),
        ("blocks_bridged.organizacion.details.spectral.score_spec_coherence",
            0.15, 0.65, 0.15, 0.85, ("GT", 0.95), 0.8),
        ("blocks_bridged.organizacion.details.morph_consistency_01",
            0.00, 0.35, 0.00, 0.50, ("HF_EXIT_MORPHC", None), 1.0),
        ("blocks_bridged.organizacion.details.clusters.cluster_fracs__max",
            0.15, 0.55, 0.15, 0.70, ("HF_EXIT_CLUST", None), 1.0),

        # -------- MORFOLOGÍA (QRS confidence baja) --------
        ("blocks_bridged.morfologia.details.qrs_confidence_adj",
            0.00, 0.35, 0.00, 0.45, ("HF_EXIT_QRS_CONF", None), 1.2),

        # qrs_width_ms no definido/inestable → NO lo usamos para score (solo para “salida” si se estabiliza)
        ("blocks_bridged.morfologia.details.qrs_width_ms",
            -1.0, 1e9, -1.0, 1e9, ("WIDTH_STABLE_EXIT", None), 0.0),
    ],
}


def _rupture(v: float, rule: Tuple[str, Any], ctx: Dict[str, Any]) -> bool:
    op, thr = rule
    if v is None:
        return False

    if op == "LT":
        return v < float(thr)
    if op == "GT":
        return v > float(thr)
    if op == "GE":
        return v >= float(thr)

    # --- Rupturas/salidas específicas ---
    if op == "HF_EXIT_SQI":
        # Si SQI se vuelve muy alto sostenido, probablemente ya no HF
        return v > 0.80

    if op == "HF_EXIT_ECG_RATIO":
        # Si ECG domina, ya no HF
        return v > 0.60

    if op == "HF_EXIT_FLATNESS":
        # Si flatness baja mucho, vuelve espectro “cardíaco”
        return v < 0.20

    if op == "HF_EXIT_ENE":
        # Si baja energía, ya no hay HF dominante
        return v < 0.45

    if op == "HF_EXIT_ENE_PCT":
        # Si ene_pct sube mucho, ECG recupera dominio (no HF)
        return v > 0.30

    if op == "LEADOFF_SUSPECT":
        # AMP muy baja con flatness alta -> lead-off/entrada flotante
        flat = get_path(ctx, "blocks_raw._base_metrics.df_hz.spectral_flatness")
        if flat is not None and flat >= 0.35 and v < 0.15:
            return True
        return False

    if op == "SAT_RUPTURE":
        # Saturación fuerte (no “solo HF”)
        return v > 0.065

    if op == "SAT_AMP_RUPTURE":
        # Artefacto extremo: amplitud absurda + clipping típicamente alto (lo dejamos solo por amplitud aquí)
        return v > 12.0

    if op == "WIDTH_STABLE_EXIT":
        # Si QRS width se vuelve estable fisiológico (80–220ms), sugiere que vuelve QRS real
        # (esto no es “ruptura dura”, es salida del episodio HF)
        return 80.0 <= v <= 220.0

    return False


def evaluate_electrocauterio_hf_v10(
    blocks_raw: Dict[str, Any],
    blocks_bridged: Dict[str, Any]
) -> EpisodeResult:
    ctx = {"blocks_raw": blocks_raw, "blocks_bridged": blocks_bridged}

    var_evals: List[VarEval] = []
    explain: List[str] = []

    w_sum = w_ok = rupture_w = 0.0
    hits = avail = 0
    rupture_flags: List[str] = []

    # Señales de “sale de HF” hacia ritmo real
    exit_to_real_rhythm = False
    severe_saturation = False
    lead_off_like = False

    # Salida a ritmo real (criterio compuesto del propio texto):
    p_ecg = get_path(ctx, "blocks_raw._base_metrics.sqi.p_ecg_ratio")
    qrs_conf = get_path(ctx, "blocks_bridged.morfologia.details.qrs_confidence_adj")
    flat = get_path(ctx, "blocks_raw._base_metrics.df_hz.spectral_flatness")
    rr_short = get_path(ctx, "blocks_bridged.twave.metrics.rr_short_frac")

    if p_ecg is not None and qrs_conf is not None and flat is not None and rr_short is not None:
        if p_ecg > 0.60 and qrs_conf > 0.55 and flat < 0.25 and rr_short < 0.30:
            exit_to_real_rhythm = True

    clipping = get_path(ctx, "blocks_raw._base_metrics.sqi.clipping_pct")
    amp_ptp = get_path(ctx, "blocks_raw._base_metrics.amp_ptp_mv")
    amp_val = get_path(ctx, "blocks_bridged.amplitud.val")

    if clipping is not None and clipping > 0.065:
        severe_saturation = True
    if amp_ptp is not None and amp_ptp > 12.0:
        severe_saturation = True

    if amp_val is not None and flat is not None and flat >= 0.35 and amp_val < 0.15:
        lead_off_like = True

    for (path, c_lo, c_hi, t_lo, t_hi, rup_rule, w) in CFG["vars"]:
        v = get_path(ctx, path)
        if v is None:
            var_evals.append(VarEval(path, None, "MISSING", w))
            continue

        avail += 1
        w_sum += w

        if _rupture(v, rup_rule, ctx):
            rupture_w += w
            rupture_flags.append(f"RUPTURE:{path}")
            var_evals.append(VarEval(path, v, "RUPTURE", w))
            continue

        if w > 0.0:
            if in_range(v, c_lo, c_hi):
                hits += 1
                w_ok += w
                var_evals.append(VarEval(path, v, "CENTRAL", w))
            elif in_range(v, t_lo, t_hi):
                hits += 1
                w_ok += w
                var_evals.append(VarEval(path, v, "TOL_OK", w))
            else:
                var_evals.append(VarEval(path, v, "OUT", w))
        else:
            # variables informativas sin score (p.ej. qrs_width_ms)
            var_evals.append(VarEval(path, v, "INFO", w))

    ratio_ok = 0.0 if w_sum == 0 else w_ok / w_sum
    rupture_rate = 0.0 if w_sum == 0 else rupture_w / w_sum

    required_ok = (
        avail >= CFG["min_hits"] and
        ratio_ok >= CFG["min_ratio_ok"] and
        rupture_rate <= CFG["rupture_max_rate"] and
        (not exit_to_real_rhythm) and
        (not severe_saturation) and
        (not lead_off_like)
    )

    if required_ok:
        explain.append(
            "Firma compatible con electrocauterio/HF: energía alta y espectro ancho (flatness alta), "
            "ECG ratio bajo y detector saturado (rr_short_frac alto); métricas de RR/morfo no fiables."
        )

        if flat is not None and flat >= 0.35 and p_ecg is not None and p_ecg <= 0.35:
            explain.append("HF dominante probable (quirófano): flatness alta + p_ecg_ratio bajo.")
        else:
            explain.append("Interferencia HF probable; vigilar salida a ritmo real si sube qrs_conf y baja flatness.")

    return EpisodeResult(
        name=EP_NAME,
        match_score=clip01(ratio_ok),
        policy=CFG["policy"],
        required_metrics_ok=required_ok,
        rupture_flags=rupture_flags[:5],
        rupture_rate=clip01(rupture_rate),
        explain=explain[:2],
        var_evals=var_evals,
    )

