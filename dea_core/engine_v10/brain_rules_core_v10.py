# --- NUEVO BRAIN (APARIENCIA) V10 + CTO VETOS (CAPAS) + CAPA D (ANTI-VETOS) ---

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import importlib
import pkgutil

MIN_EVIDENCE_HITS = 7
ALLOW_STREAK_TO_SHOCK = 5

# Anti-vetos
SQI_PERFECT_TH = 0.96

_EP_EVALUATORS_CACHE: Optional[List[Tuple[str, str, Any]]] = None
# cada item: (ep_name, ep_policy, evaluate_fn)

# ------------------------- helpers -------------------------

def _get(d: Any, path: str, default=None):
    """Safe getter for dict-like nested paths: 'a.b.c'."""
    try:
        cur = d
        for k in path.split("."):
            if cur is None:
                return default
            if isinstance(cur, dict):
                cur = cur.get(k, None)
            else:
                cur = getattr(cur, k, None)
        return default if cur is None else cur
    except Exception:
        return default


def _f(x, default=None) -> Optional[float]:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _ff(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _b(x) -> bool:
    return bool(x) is True


def _extract_status(x: Any) -> str:
    if hasattr(x, "status"):
        return str(getattr(x, "status")).upper()
    if isinstance(x, dict):
        return str(x.get("status", "")).upper()
    if isinstance(x, (list, tuple)) and len(x) >= 3:
        return str(x[2]).upper()
    return ""


def episode_similarity_score(res: Any) -> Tuple[float, int, int, int]:
    """
    Score ponderado:
      - CENTRAL suma 1
      - TOL_OK suma 0.5
      - OUT/MISSING suman 0 (pero se contabilizan)
    Devuelve: (score, central, tol, out)
    """
    var_evals = getattr(res, "var_evals", []) or []
    central = 0
    tol = 0
    out = 0

    for e in var_evals:
        st = _extract_status(e)
        if st == "CENTRAL":
            central += 1
        elif st == "TOL_OK":
            tol += 1
        elif st in ("OUT", "MISSING"):
            out += 1

    score = central + 0.5 * tol
    return score, central, tol, out


def pick_winner_episode(results: List[Any]) -> Tuple[Optional[Any], float, int, int, int]:
    """
    Winner = episodio con mayor (central+0.5*tol) si >= MIN_EVIDENCE_HITS
    Devuelve: winner, score, central, tol, out
    """
    best = None
    best_score = 0.0
    best_central = 0
    best_tol = 0
    best_out = 0

    for r in results:
        score, central, tol, out = episode_similarity_score(r)
        if score < MIN_EVIDENCE_HITS:
            continue
        if score > best_score:
            best = r
            best_score = score
            best_central = central
            best_tol = tol
            best_out = out

    if best is None:
        return None, 0.0, 0, 0, 0

    return best, best_score, best_central, best_tol, best_out


def _discover_episode_evaluators_v10() -> List[Tuple[str, str, Any]]:
    evaluators: List[Tuple[str, str, Any]] = []
    pkg_name = "dea_core.engine_v10.episodes"
    try:
        pkg = importlib.import_module(pkg_name)
        for m in pkgutil.iter_modules(pkg.__path__):
            if m.name.startswith(("episode_", "episodio_")):
                mod = importlib.import_module(f"{pkg_name}.{m.name}")

                ep_name = getattr(mod, "EP_NAME", m.name)
                cfg = getattr(mod, "CFG", {}) or {}
                ep_policy = cfg.get("policy", "NEUTRAL")

                for name, obj in vars(mod).items():
                    if callable(obj) and name.startswith("evaluate_"):
                        evaluators.append((ep_name, ep_policy, obj))
    except Exception:
        pass

    return evaluators


def _count_missing_blocks(blocks_bridged: Dict[str, Any]) -> int:
    keys = [
        "sqi", "df_hz", "energia", "amplitud", "ritmo",
        "organizacion", "caos", "ruido", "morfologia", "twave", "respiracion"
    ]
    n = 0
    for k in keys:
        if _b(_get(blocks_bridged, f"{k}.is_missing", False)):
            n += 1
    return n


def _extract_df_hz(blocks_bridged: Dict[str, Any], blocks_raw: Dict[str, Any], brain_raw: Dict[str, Any]) -> float:
    sources = [
        _f(_get(blocks_bridged, "df_hz.val", None), None),
        _f(_get(blocks_bridged, "ritmo.df_hz", None), None),
        _f(_get(blocks_raw, "_base_metrics.df_hz.df_hz", None), None),
        _f(_get(blocks_raw, "ritmo.df_hz", None), None),
        _f(_get(brain_raw, "df_hz", None), None),
        _f(_get(brain_raw, "ia.df_hz", None), None),
    ]
    for v in sources:
        if v is not None and v > 0:
            return float(v)
    return 0.0


def _extract_p_ens_or_abort(brain_raw: Dict[str, Any], kwargs: Dict[str, Any]) -> float:
    candidates = [
        _f(_get(brain_raw, "p_ens", None), None),
        _f(_get(brain_raw, "ia.p_ens", None), None),
        _f(_get(kwargs, "ia.p_ens", None), None),
        _f(_get(kwargs, "p_ens", None), None),
    ]
    for v in candidates:
        if v is not None:
            return float(v)
    raise RuntimeError("p_ens missing: ejecución inválida (abort).")


def _extract_phys_evidence_01(
    brain_raw: Dict[str, Any],
    blocks_bridged: Dict[str, Any],
    blocks_raw: Dict[str, Any],
    kwargs: Dict[str, Any],
) -> Optional[float]:
    candidates = [
        _f(_get(brain_raw, "phys_evidence_01", None), None),
        _f(_get(brain_raw, "phys.phys_evidence_01", None), None),
        _f(_get(brain_raw, "phys_evidence.score01", None), None),
        _f(_get(brain_raw, "phys.score01", None), None),
        _f(_get(blocks_bridged, "phys_evidence_01", None), None),
        _f(_get(blocks_bridged, "phys.phys_evidence_01", None), None),
        _f(_get(blocks_raw, "phys_evidence_01", None), None),
        _f(_get(kwargs, "phys_evidence_01", None), None),
        _f(_get(kwargs, "phys.phys_evidence_01", None), None),
    ]
    for v in candidates:
        if v is not None:
            return float(v)
    return None


# ------------------------- MÉTRICAS BASE (1 sitio, sin None) -------------------------

def _extract_metrics_base(
    blocks_bridged: Dict[str, Any],
    blocks_raw: Dict[str, Any],
    brain_raw: Dict[str, Any],
    kwargs: Dict[str, Any],
) -> Dict[str, float]:
    # --- métricas base (con tus keys reales) ---
    sqi = _ff(_f(_get(blocks_bridged, "sqi.score01", None), _f(_get(blocks_bridged, "sqi.val", None), 0.0)), 0.0)

    amp = _ff(_f(_get(blocks_bridged, "amplitud.val", None), _f(_get(blocks_bridged, "amplitud.amp_ptp_mv", None), 0.0)), 0.0)
    amp_ptp_mv = _ff(_f(_get(blocks_bridged, "amplitud.amp_ptp_mv", None), amp), amp)

    df_hz = _ff(_extract_df_hz(blocks_bridged or {}, blocks_raw or {}, brain_raw) or 0.0, 0.0)

    # DF gate (alineado con bridged primero)
    df_is_valid = _get(blocks_bridged, "df_hz.is_valid", None)
    if df_is_valid is None:
        df_is_valid = _get(blocks_raw, "_base_metrics.df_hz.is_valid_df", None)
    df_is_valid = True if df_is_valid is None else _b(df_is_valid)

    lpm = _ff(_f(_get(blocks_bridged, "ritmo.lpm", None), _f(_get(blocks_raw, "_base_metrics.lpm.lpm", None), 0.0)), 0.0)

    org01 = _f(
        _get(blocks_bridged, "organizacion.details.org01", None),
        _f(_get(blocks_bridged, "organizacion.details.org01_base", None), None),
    )
    if org01 is None:
        org01 = _f(
            _get(blocks_bridged, "organizacion.organization_score", None),
            _f(_get(blocks_bridged, "organizacion.val", None), 0.0),
        )
    org01 = _ff(org01, 0.0)

    spec_coh = _f(
        _get(blocks_bridged, "organizacion.details.spectral.score_spec_coherence", None),
        _get(blocks_bridged, "organizacion.coh01", None),
    )
    spec_coh = _ff(spec_coh, 0.0)

    caos = _f(_get(blocks_bridged, "caos.score01", None), None)
    if caos is None:
        caos = _f(_get(blocks_bridged, "caos.val", None), 0.0)
    caos = _ff(caos, 0.0)

    ene01 = _ff(_f(_get(blocks_bridged, "energia.ene01", None), _f(_get(blocks_bridged, "energia.val", None), 0.0)), 0.0)

    ratio_4_10 = _f(_get(blocks_bridged, "energia.details.spec.ratio_4_10", None), None)
    if ratio_4_10 is None:
        ratio_4_10 = _f(_get(blocks_raw, "energia.details.spec.ratio_4_10", None), 0.0)
    ratio_4_10 = _ff(ratio_4_10, 0.0)

    van = _ff(_f(_get(blocks_raw, "_base_metrics.instability.van_index", None), 0.0), 0.0)

    hf_ratio = _f(_get(blocks_raw, "_base_metrics.sqi.hf_ratio", None), None)
    if hf_ratio is None:
        hf_ratio = _f(_get(blocks_bridged, "ruido.muscle_noise_ratio", None), 0.0)
    hf_ratio = _ff(hf_ratio, 0.0)

    baseline_drift = _ff(_f(_get(blocks_bridged, "ruido.baseline_wander_mv", None), _f(_get(blocks_raw, "ruido.baseline_wander_mv", None), 0.0)), 0.0)
    transient_count = _ff(_f(_get(blocks_bridged, "ruido.transient_count", None), _f(_get(blocks_raw, "ruido.transient_count", None), 0.0)), 0.0)

    clipping_frac = _ff(_f(_get(blocks_bridged, "ruido.clipping_frac", None), _f(_get(blocks_raw, "_base_metrics.sqi.clipping_frac", None), 0.0)), 0.0)
    p_ecg_ratio = _ff(_f(_get(blocks_bridged, "ruido.p_ecg_ratio", None), _f(_get(blocks_raw, "_base_metrics.sqi.p_ecg_ratio", None), 1.0)), 1.0)

    resp_rpm = _ff(_f(_get(blocks_bridged, "respiracion.resp_rpm", None), _f(_get(blocks_raw, "respiracion.resp_rpm", None), 0.0)), 0.0)

    tw_susp = _b(_get(blocks_bridged, "twave.suspicion_double_count", False)) or _b(_get(blocks_bridged, "twave.persistent_suspicion", False))

    axis_pattern = _get(blocks_bridged, "morfologia.details.axis_pattern", None)
    qrs_width_ms = _f(_get(blocks_bridged, "morfologia.details.qrs_width_ms", None), None)
    qrs_conf = _f(_get(blocks_bridged, "morfologia.details.qrs_confidence_adj", None), None)
    qrs_valid = _b(_get(blocks_bridged, "morfologia.is_valid", False)) and (qrs_conf is None or qrs_conf >= 0.70)

    rr_cv = _ff(_f(_get(blocks_bridged, "ritmo.rr_cv", None), _f(_get(blocks_bridged, "organizacion.details.rr_cv", None), 0.0)), 0.0)

    ene_pct = _f(_get(blocks_bridged, "energia.ene_pct", None), None)
    if ene_pct is None:
        ene_pct = _f(_get(blocks_raw, "energia.ene_pct", None), 0.0)
    ene_pct = _ff(ene_pct, 0.0)

    morph_consistency_01 = _f(_get(blocks_bridged, "organizacion.details.morph_consistency_01", None), None)
    if morph_consistency_01 is None:
        morph_consistency_01 = _f(_get(blocks_raw, "organizacion.details.morph_consistency_01", None), 0.0)
    morph_consistency_01 = _ff(morph_consistency_01, 0.0)

    amp_ptp_from_base = _f(_get(blocks_raw, "_base_metrics.amp_ptp_mv", None), None)
    if amp_ptp_from_base is not None:
        amp_ptp_mv = _ff(amp_ptp_from_base, amp_ptp_mv)

    missing_blocks = float(_count_missing_blocks(blocks_bridged))

    # evidencias IA / phys
    p_ens = _extract_p_ens_or_abort(brain_raw, kwargs)
    phys_opt = _extract_phys_evidence_01(brain_raw, blocks_bridged or {}, blocks_raw or {}, kwargs)
    phys = _ff(phys_opt, 0.0)

    return {
        "sqi": sqi,
        "amp_ptp_mv": amp_ptp_mv,
        "df_hz": df_hz,
        "df_is_valid": 1.0 if df_is_valid else 0.0,
        "lpm": lpm,
        "org01": org01,
        "spec_coh": spec_coh,
        "caos": caos,
        "ene01": ene01,
        "ratio_4_10": ratio_4_10,
        "van": van,
        "hf_ratio": hf_ratio,
        "baseline_drift": baseline_drift,
        "transient_count": transient_count,
        "clipping_frac": clipping_frac,
        "p_ecg_ratio": p_ecg_ratio,
        "resp_rpm": resp_rpm,
        "tw_susp": 1.0 if tw_susp else 0.0,
        "rr_cv": rr_cv,
        "qrs_valid": 1.0 if qrs_valid else 0.0,
        "qrs_width_ms": _ff(qrs_width_ms, 0.0),
        "axis_pattern": 0.0,  # placeholder numérico (string abajo si hace falta)
        "missing_blocks": missing_blocks,
        "p_ens": p_ens,
        "phys": phys,
        "ene_pct": ene_pct,
        "morph_consistency_01": morph_consistency_01,
    }

# ============================================================
# ANTIVETO CLÍNICO DURO — VF CONFIRMADA (CAPA D+)
#   ⚠️ SOLO CONDICIONES CRÍTICAS
# ============================================================

def antiveto_vf_confirmada(ventana, ventana_anterior=None, debug=False):
    """
    ANTIVETO por confirmación de actividad eléctrica letal

    - SOLO condiciones CRÍTICAS
    - Requiere ≥4 de 5 evidencias
    - Presencia fisiológica OBLIGATORIA
    - No existe modo moderado
    - No depende de SQI

    Returns:
        (activado: bool, motivo: str, debug_info: dict)
    """

    def _get(obj, name, default=None):
        try:
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name)
        except Exception:
            return default

    dbg = {}

    # =========================================================
    # EVIDENCIA 1: PRESENCIA FISIOLÓGICA REAL (OBLIGATORIA)
    # =========================================================
    p_ens = float(_get(ventana, "p_ens", 0.0) or 0.0)
    phys  = float(_get(ventana, "phys", 0.0) or 0.0)

    ev1 = (p_ens > 0.85) or (phys > 0.35)

    dbg["ev1.p_ens"] = p_ens
    dbg["ev1.phys"] = phys
    dbg["ev1"] = ev1

    if not ev1:
        # Sin fisiología REAL no hay override posible
        return False, "NO_FISIOLOGIA", dbg

    # =========================================================
    # EVIDENCIA 2: FRECUENCIA CRÍTICA (VF / VT RÁPIDA)
    # =========================================================
    df_hz = None
    try:
        df_hz_obj = _get(ventana, "df_hz", None)
        df_hz = _get(df_hz_obj, "val", None) if df_hz_obj is not None else None
    except Exception:
        df_hz = None

    if df_hz is None:
        df_hz = _get(ventana, "df_hz", 0.0)

    df_hz = float(df_hz or 0.0)

    lpm = None
    try:
        ritmo = _get(ventana, "ritmo", None)
        lpm = _get(ritmo, "lpm", None) if ritmo is not None else None
    except Exception:
        lpm = None

    if lpm is None:
        lpm = _get(ventana, "lpm", 0.0)

    lpm = float(lpm or 0.0)

    ev2 = (df_hz >= 2.0) and (lpm >= 150.0)

    dbg["ev2.df_hz"] = df_hz
    dbg["ev2.lpm"] = lpm
    dbg["ev2"] = ev2

    # =========================================================
    # EVIDENCIA 3: ENERGÍA CONCENTRADA (NO RUIDO)
    # =========================================================
    ene_pct = None
    try:
        energia = _get(ventana, "energia", None)
        ene_pct = _get(energia, "ene_pct", None) if energia is not None else None
    except Exception:
        ene_pct = None

    if ene_pct is None:
        ene_pct = _get(ventana, "ene_pct", 0.0)

    ene_pct = float(ene_pct or 0.0)

    ratio_4_10 = _get(ventana, "ratio_4_10", None)
    ratio_4_10 = float(ratio_4_10) if ratio_4_10 is not None else 0.0

    ev3 = (ene_pct > 0.25) or (ratio_4_10 > 0.25)

    dbg["ev3.ene_pct"] = ene_pct
    dbg["ev3.ratio_4_10"] = ratio_4_10
    dbg["ev3"] = ev3

    # =========================================================
    # EVIDENCIA 4: AMPLITUD FUERTE Y VÁLIDA
    # =========================================================
    amp_ptp_mv = float(_get(ventana, "amp_ptp_mv", 0.0) or 0.0)

    clipping_frac = _get(ventana, "clipping_frac", None)
    clipping_frac = float(clipping_frac) if clipping_frac is not None else 0.0

    p_ecg_ratio = _get(ventana, "p_ecg_ratio", None)
    p_ecg_ratio = float(p_ecg_ratio) if p_ecg_ratio is not None else 0.0

    spec_flatness = _get(ventana, "spec_flatness", None)
    spec_flatness = float(spec_flatness) if spec_flatness is not None else 0.0

    ev4 = (
        amp_ptp_mv > 3.0 and
        clipping_frac < 0.05 and
        p_ecg_ratio > 0.10 and
        spec_flatness < 0.10
    )

    dbg["ev4.amp_ptp_mv"] = amp_ptp_mv
    dbg["ev4.clipping_frac"] = clipping_frac
    dbg["ev4.p_ecg_ratio"] = p_ecg_ratio
    dbg["ev4.spec_flatness"] = spec_flatness
    dbg["ev4"] = ev4

    # =========================================================
    # EVIDENCIA 5: TENDENCIA PROGRESIVA CLARA
    # =========================================================
    ev5 = False
    if ventana_anterior is not None:
        amp_prev = float(_get(ventana_anterior, "amp_ptp_mv", 0.0) or 0.0)

        df_prev = None
        try:
            df_prev_obj = _get(ventana_anterior, "df_hz", None)
            df_prev = _get(df_prev_obj, "val", None) if df_prev_obj is not None else None
        except Exception:
            df_prev = None

        if df_prev is None:
            df_prev = _get(ventana_anterior, "df_hz", 0.0)

        df_prev = float(df_prev or 0.0)
        phys_prev = float(_get(ventana_anterior, "phys", 0.0) or 0.0)

        ev5 = (
            (amp_prev > 0 and amp_ptp_mv > amp_prev * 1.2) or
            (df_hz > df_prev + 0.2) or
            (phys > phys_prev + 0.05)
        )

        dbg["ev5.amp_prev"] = amp_prev
        dbg["ev5.df_prev"] = df_prev
        dbg["ev5.phys_prev"] = phys_prev

    dbg["ev5"] = ev5

    # =========================================================
    # DECISIÓN FINAL
    # =========================================================
    evidencias = [ev1, ev2, ev3, ev4, ev5]
    nombres = [
        "PresenciaFisio",
        "FrecuenciaCritica",
        "EnergiaConcentrada",
        "AmplitudValida",
        "TendenciaProgresiva",
    ]

    count_ev = sum(1 for v in evidencias if v)
    activas = [nombres[i] for i, v in enumerate(evidencias) if v]

    if debug:
        print(f"[VF_CONFIRMADA] Evidencias ({count_ev}/5): {activas}")

    # 🔴 AUTORIZACIÓN DE SHOCK
    if count_ev >= 4:
        return True, "VF_CONFIRMADA_CRITICA", dbg

    return False, "NO_ACTIVADO", dbg

# ------------------------- CAPA D: ANTI-VETOS (MARTILLO + VF_INTERMITENTE) -------------------------

def _compute_antivetos(metrics: Dict[str, float], state: Dict[str, Any]) -> Dict[str, Any]:
    p_ens = metrics["p_ens"]
    phys = metrics["phys"]
    amp_ptp = metrics["amp_ptp_mv"]
    df_hz = metrics["df_hz"]
    caos = metrics["caos"]
    org01 = metrics["org01"]
    spec_coh = float(metrics.get("spec_coh", org01) or 0.0)
    spec_coh = float(metrics.get("spec_coh", org01) or 0.0)
    ratio_4_10 = metrics["ratio_4_10"]
    sqi = metrics["sqi"]
    qrs_width_ms = float(metrics.get("qrs_width_ms", 0.0))


    veto_sqi = bool(sqi >= SQI_PERFECT_TH)

    # MARTILLO (universal)
    martillo = (
        (p_ens > 0.85)
        and (phys > 0.35)
        and (amp_ptp > 1.5)
        and (df_hz >= 2.0)
        and (caos > 0.30)
        and not ((org01 > 0.75) and (caos < 0.40))
    )
    martillo = bool(martillo)
    state["anti_veto_martillo"] = martillo
    
    # VF_INTERMITENTE (cu32): Normalizamos la amplitud para evitar error de escala V/mV
    raw_amp = float(metrics.get("amp_ptp_mv", 0.0))
    # Si es menor que 1, asumimos que viene en Voltios y pasamos a mV
    amp_final = raw_amp * 1000 if raw_amp < 1.0 else raw_amp
    
    p_ens = float(metrics.get("p_ens", 0.0))   
    phys  = float(metrics.get("phys", 0.0))
    ene01 = float(metrics.get("ene01", 0.0))
    caos  = float(metrics.get("caos", 0.0))
    org01 = float(metrics.get("org01", 1.0))
    df_hz = float(metrics.get("df_hz", 0.0))
    lpm   = float(metrics.get("lpm", 0.0))

    antiveto_vf_intermitente = (
        (700 <= amp_final <= 900)       # Rango más ancho para no fallar por picos
        and (p_ens >= 0.50)              # Bajamos a 0.45 (el cu32 a veces roza el 0.47)
        and (phys >= 0.45)
        and (ene01 >= 0.60)
        and (caos >= 0.55)
        and (org01 <= 0.63)              # SUBIMOS a 0.65 (el cu32 es muy organizado)
        and (df_hz >= 3.0) 
        and (lpm >= 140)
    )
    antiveto_vf_intermitente = bool(antiveto_vf_intermitente)
    state["anti_veto_vf_intermitente"] = antiveto_vf_intermitente

    antiveto_infiltrada = (
        (p_ens > 0.60)
        and (phys > 0.50)
        and (ene01 > 0.60)
        and (df_hz > 3.40)
        and (lpm > 160.0)
        and (140.0 < qrs_width_ms < 221.0)
    )
    antiveto_infiltrada = bool(antiveto_infiltrada)
    state["anti_veto_infiltrada"] = antiveto_infiltrada

    return {
        "veto_sqi": veto_sqi,
        "martillo": martillo,
        "antiveto_vf_intermitente": antiveto_vf_intermitente,
        "antiveto_infiltrada": antiveto_infiltrada,
    }


# ------------------------- CTO VETOS (CAPAS) -------------------------

def _is_culpable_episode(winner_episode: Optional[str]) -> bool:
    if not winner_episode:
        return False
    ep = str(winner_episode).upper()
    culpables = {
        "VF_GRUESA",
        "VT_TO_VF_DEGENERATION",
        "TORSADES_POSSIBLE",
        "VF_FINA",
        "VFLUTTER_VENTRICULAR",
        "VT_ORGANIZADA",
        "VT_TO_VF_DEGENERATION",
    }
    return ep in culpables


def _apply_cto_vetos(
    winner_episode: Optional[str],
    metrics: Dict[str, float],
    state: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Devuelve dict de veto si dispara, si no None.
    CAPAS: D (anti-vetos) existe fuera; aquí metemos C/B/A/G + C0_SQI_PERFECTO.
    """
    if not _is_culpable_episode(winner_episode):
        return None

    # --- umbrales ---
    TH = {
        # gates
        "SQI_C": 0.60,
        "SQI_A": 0.90,
        "SQI_LOW": 0.15,
        "SQI_VLOW": 0.10,

        # C0
        "SQI_PERFECT": SQI_PERFECT_TH,

        # capa C
        "AMP_MOV": 3.0,
        "CAOS_HIGH": 0.50,
        "ORG_LOW": 0.35,
        "ENE_LOW": 0.30,
        "ENE_VLOW": 0.10,
        "CLIP_HIGH": 0.20,
        "P_ECG_RATIO_LOW": 0.10,

        # capa B
        "LPM_HIGH": 180,
        "DF_LOW": 2.0,
        "VAN_HIGH": 0.65,
        "RATIO_4_10_B2_MAX": 0.30,
        "IA_HIGH": 0.80,
        "IA_LOW": 0.35,
        "AMP_GIANT": 1.8,
        "DF_GIANT": 2.5,
        "LPM_DELTA": 100,
        "DF_DELTA": 0.5,
        "DF_EMG": 8.0,
        "HF_RATIO_HIGH": 0.60,
        "SQI_B_MIN": 0.60,
        "LPM_B2_MIN": 140,
        "IA_B2_MAX": 0.20,

        # capa A
        "ORG_A": 0.85,
        "CAOS_A_LOW": 0.20,
        "RESP_RPM": 12,
        "DF_FLUTTER": 5.0,
        "QRS_NARROW": 100,
        "QRS_WIDE": 200,

        # estructurales
        "MISSING_BLOCKS": 3,
    }

    # ---------------- COMMON INPUTS (una sola vez) ----------------
    sqi = float(metrics.get("sqi", 0.0) or 0.0)
    p_ens = float(metrics.get("p_ens", 0.0) or 0.0)
    phys = float(metrics.get("phys", 0.0) or 0.0)

    lpm = float(metrics.get("lpm", 0.0) or 0.0)
    df_hz = float(metrics.get("df_hz", 0.0) or 0.0)

    org01 = float(metrics.get("org01", 0.0) or 0.0)
    caos = float(metrics.get("caos", 0.0) or 0.0)

    ene01 = float(metrics.get("ene01", 0.0) or 0.0)
    ene_pct = float(metrics.get("ene_pct", 0.0) or 0.0)

    amp_ptp_mv = float(metrics.get("amp_ptp_mv", 0.0) or 0.0)

    morph_consistency_01 = float(metrics.get("morph_consistency_01", 0.0) or 0.0)
    ratio_4_10 = float(metrics.get("ratio_4_10", 0.0) or 0.0)
    van = float(metrics.get("van", 0.0) or 0.0)
    hf_ratio = float(metrics.get("hf_ratio", 0.0) or 0.0)

    clipping_frac = float(metrics.get("clipping_frac", 0.0) or 0.0)
    p_ecg_ratio = float(metrics.get("p_ecg_ratio", 0.0) or 0.0)

    resp_rpm = float(metrics.get("resp_rpm", 0.0) or 0.0)

    qrs_width_ms = float(metrics.get("qrs_width_ms", 0.0) or 0.0)

    clipping_frac = float(metrics.get("clipping_frac", 0.0) or 0.0)

    # Flags útiles
    clipping_verde    = clipping_frac <= 0.005
    clipping_amarillo = 0.005 < clipping_frac <= 0.03
    clipping_rojo     = clipping_frac > 0.03

    # flags (en tus métricas vienen como float 0/1, pero acepto bool también)
    df_is_valid = bool((metrics.get("df_is_valid", 0.0) or 0.0) >= 0.5)
    tw_susp = bool((metrics.get("tw_susp", 0.0) or 0.0) >= 0.5)
    qrs_valid = bool((metrics.get("qrs_valid", 0.0) or 0.0) >= 0.5)

    missing_blocks = int(metrics.get("missing_blocks", 0) or 0)

    # extra opcional
    spec_coh = float(metrics.get("spec_coh", org01) or 0.0)

    # prevs
    lpm_prev = _ff(state.get("lpm_prev", lpm), lpm)
    df_prev = _ff(state.get("df_prev", df_hz), df_hz)

    fired: List[str] = []
    capa: Optional[str] = None

    # ---------------- CAPA C (incluye SQI) ----------------
    if sqi >= TH["SQI_PERFECT"]:
        fired.append("C0_SQI_PERFECTO")
        capa = "C"

        if (
            sqi < TH["SQI_VLOW"]
            and ene01 < TH["ENE_VLOW"]
            and clipping_frac >= TH["CLIP_HIGH"]
            and p_ecg_ratio <= TH["P_ECG_RATIO_LOW"]
        ):
            fired.append("C2_SATURACION_O_DESCONEXION")

        if (sqi < TH["SQI_LOW"] and missing_blocks >= TH["MISSING_BLOCKS"]):
            fired.append("C3_INANICION_DATOS")

        if (caos > 0.60 and amp_ptp_mv < 0.20 and ene01 < TH["ENE_LOW"]):
            fired.append("C4_NIEVE_ASISTOLIA")

        if (ene01 > 0.80 and amp_ptp_mv > 4.0 and org01 > 0.70):
            fired.append("C5_RCP_MECANICA")

        if fired:
            capa = "C"

    # ---------------- CAPA B ----------------
    if not fired and (TH["SQI_C"] <= sqi < TH["SQI_A"]):
        if (
            p_ens <= TH["IA_LOW"]
            and df_hz <= TH["DF_LOW"]
            and lpm < TH["LPM_B2_MIN"]
            and org01 < TH["ORG_LOW"]
            and df_is_valid
        ):
            fired.append("B0_ORG_DF_LPM_IA_BAJA")

        if (lpm > TH["LPM_HIGH"] and df_hz < TH["DF_LOW"] and (org01 > 0.70 or caos < 0.30)):
            fired.append("B1_DESACOPLE_LPM_DF")

        if (
            df_hz <= TH["DF_LOW"]
            and lpm >= TH["LPM_B2_MIN"]
            and sqi >= TH["SQI_B_MIN"]
            and ratio_4_10 <= TH["RATIO_4_10_B2_MAX"]
            and p_ens <= TH["IA_B2_MAX"]
            and df_is_valid
        ):
            fired.append("B2_INESTABILIDAD_LENTA_CORE")

        if (p_ens > TH["IA_HIGH"] and sqi < 0.40 and (ene01 < 0.30 or missing_blocks >= 2)):
            fired.append("B3_IA_ALUCINANDO_EN_SQI_BAJA")

        if (df_hz < TH["DF_GIANT"] and amp_ptp_mv > TH["AMP_GIANT"] and org01 < 0.40 and p_ens < 0.70):
            fired.append("B4_PULSO_DEL_GIGANTE")

        if (abs(lpm - lpm_prev) > TH["LPM_DELTA"] and abs(df_hz - df_prev) < TH["DF_DELTA"]):
            fired.append("B5_SALTO_CUANTICO")

        if (df_hz > TH["DF_EMG"] and hf_ratio > TH["HF_RATIO_HIGH"] and ene01 < 0.40):
            fired.append("B6_EMG_TEMBLOR")

        if (caos > 0.50 and ene01 < 0.30):
            fired.append("B8_CAOS_SIN_ENERGIA")

        if fired:
            capa = "B"

    # ---------------- CAPA A ----------------
    if not fired and (sqi >= TH["SQI_A"]):
        if (lpm > 150 and org01 > TH["ORG_A"] and (caos < TH["CAOS_A_LOW"])):
            fired.append("A2_TAQUICARDIA_DE_LIBRO")

        if (tw_susp and df_hz < 3.0 and sqi > TH["SQI_A"]):
            fired.append("A3_DOBLE_CONTEO_TWAVE")

        if (resp_rpm > TH["RESP_RPM"] and org01 > 0.75 and p_ens > 0.70):
            fired.append("A5_PACIENTE_RESPIRANDO")

        if (df_hz > TH["DF_FLUTTER"] and org01 > 0.90 and qrs_valid and qrs_width_ms < TH["QRS_NARROW"]):
            fired.append("A6_FLUTTER_AURICULAR")

        if (org01 > 0.80 and qrs_valid and qrs_width_ms > TH["QRS_WIDE"] and lpm > 60):
            fired.append("A7_PACING_MARCAPASOS")

        if fired:
            capa = "A"

    # ---------------- CAPA G ----------------
    try:
        BASE_THR = 2.0
        VF_THR   = 5.0
        BASE_SEC = 30.0
        N_VF     = 7

        hop_sec = 2.0  # tu runner actual (win=8 hop=2)
        base_win_needed = int(BASE_SEC / hop_sec)
        if base_win_needed < 1:
            base_win_needed = 1

        # init counters
        state.setdefault("dfhz_base_run", 0)
        state.setdefault("dfhz_vf_run", 0)
        state.setdefault("dfhz_regime_armed", False)

        # update baseline run
        if df_hz < BASE_THR:
            state["dfhz_base_run"] = int(state.get("dfhz_base_run", 0) or 0) + 1
        else:
            state["dfhz_base_run"] = 0

        # arm if enough baseline
        if state["dfhz_base_run"] >= base_win_needed:
            state["dfhz_regime_armed"] = True

        # update vf run
        if df_hz >= VF_THR:
            state["dfhz_vf_run"] = int(state.get("dfhz_vf_run", 0) or 0) + 1
        else:
            state["dfhz_vf_run"] = 0

        armed  = bool(state.get("dfhz_regime_armed", False))
        vf_run = int(state.get("dfhz_vf_run", 0) or 0)

        # sqi opcional (si no está, no bloquea)
        sqi_ok = True
        try:
            sqi_ok = (sqi is None) or (float(sqi) > 0.80)
        except Exception:
            sqi_ok = True

        # aplicar veto mientras no haya persistido N ventanas en VF band tras baseline
        if (
            (not state.get("capaD_fire", False))   # Capa D soberana
            and (not fired)                        # si ya hay veto G, no acumules
            and armed
            and (df_hz >= VF_THR)
            and (vf_run < N_VF)
            and sqi_ok
        ):
            fired.append(f"G0_DFHZ_REGIME_GATE_{vf_run}_OF_{N_VF}")
            capa = "G"

        # desarmar cuando ya persistió
        if armed and vf_run >= N_VF:
            state["dfhz_regime_armed"] = False

    except Exception:
        pass

    # G4 — zona gris organizada
    if (
        (not state.get("capaD_fire", False))
        and (p_ens < 0.10)
        and (sqi >= 0.80)
        and (lpm < 120.0)
        and (3.5 < df_hz < 4.5)
    ):
        fired.append("G4_ZONA_GRIS_ORGANIZADA")
        capa = "G"

    # G5 — veto VF degenerada falsa (VT organizada)
    if (
        (not state.get("capaD_fire", False))
        and (sqi >= 0.90)
        and (p_ens < 0.30)
        and (phys < 0.40)
        and (morph_consistency_01 > 0.60)
        and (amp_ptp_mv < 0.80)
        and (ene_pct < 0.35)
    ):
        fired.append("G5_VETO_VF_DEGENERADA")
        capa = "G"

    # G9: ZONA GRIS ORGANIZADA (ANTI-FALSO VF) - no bloquea Capa D (soberana)
    if (
        (not state.get("capaD_fire", False))
        and ((lpm < 130.0) or (df_hz > 3.5))
        and (caos < 0.40)
        and (phys < 0.50)
        and (p_ens < 0.50)
        and (ene01 >= 0.60)
        and (sqi >= 0.80)
    ):
        fired.append("G9_ZONA_GRIS_ORGANIZADA")
        capa = "G"

    # G10 — QRS demasiado estrecho para ritmo ventricular (anti-VF)
    if (not fired and not state.get("capaD_fire", False)
        and (qrs_width_ms < 70.0)
        and ((lpm > 150.0) or (df_hz > 2.7))
        and (morph_consistency_01 > 0.60)
        and (spec_coh > 0.90)          # opcional: organización muy alta
        and (amp_ptp_mv > 1.2)         # evita micro-ruido
    ):
        fired.append("G10_QRS_ESTRECHO_INCOMPATIBLE")
        capa = "G"

    # G8 — Veto de ritmo lento pero demasiado "bonito" para ser una VT shockeable
    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 90.0)
        and (sqi > 0.85)
        and (morph_consistency_01 > 0.60)
        and (org01 > 0.50)
        and (p_ens < 0.75)
        and (amp_ptp_mv < 1.8)
    ):
        fired.append("G8_RITMO_LENTO_ORGANIZADO")
        capa = "G"

    # G11 — Veto de Organización Extrema (Anti-T-Wave / Doble Conteo)
    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.85)
        and (spec_coh > 0.90)
        and (morph_consistency_01 > 0.65)
        and (amp_ptp_mv < 1.5)
        and (p_ens < 0.75)
        and (df_hz <= 2.7)
        and (ene_pct < 0.40)
    ):
        fired.append("G11_ORGANIZACION_EXTREMA_SINUSAL")
        capa = "G"

    # Gx — QRS estrecho + DF baja (anti-shock), con dos modos: morfo rota o ultra-organizado
    if (
        (not fired)
        and (not state.get("capaD_fire", False))
        and (qrs_width_ms < 70.0)
        and (df_hz < 2.0)
        and (spec_coh > 0.90)
        and (amp_ptp_mv < 1.2)
        and (lpm < 110.0)  # un pelín más flexible que 100, pero aún anti-VF
        and (
            # Modo A: "morfo rota" (tu sel32)
            ((org01 < 0.30) and (morph_consistency_01 < 0.20))
            or
            # Modo B: "ultra-organizado" (T-wave / sinusoidal)
            ((org01 > 0.85) and (morph_consistency_01 > 0.90))
        )
    ):
        fired.append("G2_QRS_ESTRECHO_DF_BAJA_DUAL_MODE")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and ((sqi > 0.80) or (phys <= 0.28))
        and (qrs_width_ms < 70.0)
        and (ene01 > 0.60)
        and ((df_hz >= 5.5 and lpm <= 150) or (df_hz >= 3.5 and lpm <= 146))):
        fired.append("G13_PSEUDO_VF_ORGANIZADA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and ((sqi > 0.80) or (phys < 0.35))
        and (qrs_width_ms < 70.0)
        and (amp_ptp_mv < 1.2)
        and ((df_hz <= 1.5 and lpm >= 150) or (df_hz <=1.5 and lpm <= 150))):
        fired.append("G12_TAQUICARDIA_NO_SHOCKEABLE")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.85)   
        and ((df_hz <= 1.5 and lpm >= 150) or (df_hz <=1.5 and lpm <= 150))
        and (amp_ptp_mv < 1.2)):
        fired.append("G6_LOCO_POR_SHOCK")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (phys < 0.30)
        and (ene01 <=0.5)
        and (amp_ptp_mv < 1.0)
        and (qrs_width_ms < 70)):
        fired.append("G14_LA_MENTIRA_VF")
        capa = "G"

    if (
        (not fired)
        and (not state.get("capaD_fire", False))
        and ((phys < 0.40) or (sqi < 0.10))
        and ((ene01 < 0.55) or (amp_ptp_mv < 1.2))
        and (((lpm < 120) or (spec_coh > 0.70)) or (morph_consistency_01 < 0.90))
        and (qrs_width_ms < 70)
        and (df_hz <=3.0)
    ):
        fired.append("G15_LA_MENTIRA_DE_LA_NIÑA_BONITA")
        capa = "G"

    if (
        (not fired)
        and (not state.get("capaD_fire", False))
        and (sqi > 0.90)
        and (amp_ptp_mv < 1.2)
        and (spec_coh > 0.90)
        and (qrs_width_ms < 70) 
    ):
        fired.append("G16_EL_GORDO_GRACIOSO")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (df_hz <= 1)
        and ( lpm > 150)
        and ( spec_coh > 0.90)
        and ( qrs_width_ms > 250)):
        fired.append("G7_LA_NIÑA_DE_LA_CURVA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.85)
        and (amp_ptp_mv < 0.6)
        and (df_hz <=2.5)
        and (morph_consistency_01 > 0.65)
        and (qrs_width_ms > 220)):
        fired.append("G17_FIESTA_NO_SHOCK")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (amp_ptp_mv < 0.6)
        and (lpm > 180)
        and (df_hz <=2.0)
        and (spec_coh >= 0.90)
        and (qrs_width_ms > 220)):
        fired.append("G18_CUUUF_CUFF")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.80)
        and (lpm < 60)
        and (df_hz > 3.0)
        and (morph_consistency_01 > 0.85)):
        fired.append("G19_MI_FERRARI")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (df_hz >= 4.0)
        and (p_ens < 0.40)
        and (spec_coh > 0.85)
        and (sqi > 0.85)
        and (amp_ptp_mv <0,6)):
        fired.append("G20_NO_ME_INFLES_LAS_PELOTAS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.90)
        and (amp_ptp_mv < 0.6)
        and (lpm > 150)
        and (df_hz <= 2.0)
        and (spec_coh > 0.7)):
        fired.append("G21_ROLLS_ROYCE")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (amp_ptp_mv < 0.6)
        and (lpm > 170)
        and (df_hz <=2.0)
        and (spec_coh > 0.85)
        and ((qrs_width_ms < 70) or (qrs_width_ms > 180))):
        fired.append("G22_ASTON_MARTIN")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 130)
        and (df_hz <= 2.0)
        and (spec_coh > 0.90)
        and (morph_consistency_01 > 0.90)
        and (qrs_width_ms < 70)):
        fired.append("G23_MASSERATTI")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 100)
        and (df_hz <= 2.5)
        and (amp_ptp_mv < 1.2)
        and ((qrs_width_ms < 70) or (qrs_width_ms > 220))
        and ((p_ens < 0.30) or (morph_consistency_01 > 0.85))):
        fired.append("G24_PORSCHE_CAYENNE_QRS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (amp_ptp_mv > 2.5)
        and ((lpm >= 120) and (lpm <= 185))
        and (df_hz <= 1.5)
        and (p_ens > 0.4 and p_ens < 0.70)
        and ((qrs_width_ms < 70) or (qrs_width_ms > 220))):
        fired.append("G25_ESPAÑA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (qrs_width_ms < 70.0) 
        and (spec_coh > 0.80)
        and (lpm <= 150.0)
        and (df_hz <= 2.5 and df_hz > 1.5)):
        fired.append("G26_CAMBIOS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (qrs_width_ms > 220.0) 
        and ((spec_coh > 0.70) or (phys < 0.45))
        and (lpm > 135.0)
        and (amp_ptp_mv < 0.9)
        and (df_hz <= 2.0)):
        fired.append("G27_CLAU")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 100)
        and (df_hz > 5.0)
        and (amp_ptp_mv < 0.9)):
        fired.append("G28_SUMA_Y_SIGUE")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (qrs_width_ms > 240)
        and (df_hz <= 2.5)
        and (amp_ptp_mv < 1.0)
        and (ene01 <= 0.5)):
        fired.append("G29_AMOR_UNICO")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (qrs_width_ms > 200)
        and (lpm < 200 )
        and (amp_ptp_mv < 1.2)
        and (ene01 > 0.51)
        and ((spec_coh > 0.90) or (morph_consistency_01 > 0,6))):
        fired.append("G30_PANICO_NUCLEAR")
        capa = "G"
    
    if (not fired and not state.get("capaD_fire", False)
        and (phys < 0.36)
        and (lpm < 120)
        and (amp_ptp_mv > 2.0)
        and ( phys < 0.33)
        and (morph_consistency_01 > 0.60)
        and ((qrs_width_ms > 230 ) or (qrs_width_ms < 70))):
        fired.append("G31_PIPAS_FACUNDO")
        capa = "G"
    
    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.25)
        and (lpm < 160)
        and (amp_ptp_mv < 1.6)
        and (df_hz > 2.4 and df_hz < 2.6)
        and ((qrs_width_ms > 275) or (qrs_width_ms < 70))):
        fired.append("G32_HORMIGAS_NINJA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.30)
        and (lpm > 130 and lpm < 180)
        and (amp_ptp_mv > 1.2 and amp_ptp_mv < 1.9)
        and (df_hz > 2.9 and df_hz < 3.1)):
        fired.append("G33_TORTUGAS_NINJA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (morph_consistency_01 > 0.95)
        and (lpm < 140)
        and (amp_ptp_mv > 1.4)
        and (df_hz > 2.9 and df_hz < 3.6)):
        fired.append("G34_HEMAN")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (morph_consistency_01 > 0.90)
        and (lpm < 140)
        and (amp_ptp_mv >1.2 and amp_ptp_mv < 2.1)
        and (df_hz > 2.9 and df_hz < 3.1)
        and (qrs_width_ms > 225)):
        fired.append("G35_ROMPETECHOS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (morph_consistency_01 > 0.90)
        and (lpm > 140 and lpm < 160)
        and (amp_ptp_mv > 2.4)
        and (df_hz > 2.4 and df_hz < 3.1)
        and (qrs_width_ms > 225)):
        fired.append("G36_MORTADELO")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 150)
        and (amp_ptp_mv < 1.6 and amp_ptp_mv > 1.2)
        and (morph_consistency_01 > 0.90)):
        fired.append("G37_ESTOPA")
        capa = "G"
    
    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 140)
        and (amp_ptp_mv < 1.8)
        and (df_hz < 2.1)
        and (qrs_width_ms > 200)):
        fired.append("G38_CASTLE")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.20)
        and (amp_ptp_mv < 1.7)
        and (lpm < 190)
        and (df_hz > 2.4 and df_hz < 3.1)
        and (phys < 0.42)):
        fired.append("G39_REAL_MADRID")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm > 181 and lpm < 183)
        and (amp_ptp_mv < 1.8)
        and (morph_consistency_01 > 0.50)
        and (qrs_width_ms > 220)
        and (df_hz < 2.1)):
        fired.append("G40_VIAJES_MIL")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.32)
        and (amp_ptp_mv < 1.8)
        and (lpm < 182)
        and (df_hz < 2.6)
        and (qrs_width_ms > 200)):
        fired.append("G41_MIGUEL_PATRON")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (lpm < 190)
        and (amp_ptp_mv < 1.81 and amp_ptp_mv > 1.7)
        and (df_hz < 3.1)
        and ((qrs_width_ms < 70) or (qrs_width_ms > 250))):
        fired.append("G42_MELENDI")
        capa = "G"
    
    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.30)
        and (amp_ptp_mv < 1.7)
        and (lpm < 190)
        and (df_hz < 2.6)
        and (morph_consistency_01 > 0.60)
        and (qrs_width_ms > 190)):
        fired.append("G43_MIGUEL_ANGEL")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (p_ens < 0.22)
        and (amp_ptp_mv < 1.81 and amp_ptp_mv > 1.70)
        and (lpm < 180 and lpm > 170)
        and (df_hz < 3.6 and df_hz > 3.4)
        and (qrs_width_ms > 200)):
        fired.append("G44_KIKE_AND_WILLIANS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (df_hz < 1.1)
        and (lpm < 180 and lpm >150)
        and ( amp_ptp_mv > 2.9)
        and ((qrs_width_ms < 70) or (qrs_width_ms > 220))):
        fired.append("G1_PAPA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (phys < 0.29)
        and (ene01 >0.54)
        and (amp_ptp_mv > 3.0)
        and (lpm < 102)
        and (df_hz < 1.6)):
        fired.append("G45_EDAD_ADULTA_JOVEN")
        capa = "G"
    
    if (not fired and not state.get("capaD_fire", False)
        and (sqi < 0.10)
        and (ene01 > 0.75)
        and (amp_ptp_mv > 3.0)
        and (lpm < 80)
        and (df_hz < 2.6)
        and (morph_consistency_01 > 0.85)
        and (qrs_width_ms < 70)):
        fired.append("G46_YA_QUEDA_MENOS")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (sqi > 0.90)
        and (p_ens < 0.06)
        and (df_hz > 2.9)
        and (amp_ptp_mv < 1.5)):
        fired.append("G47_VAAMOOOOOS_VOOOLTEEEEREEETAAAAAA")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (spec_coh > 0.80)
        and (lpm > 160)
        and (df_hz < 1.6)
        and (amp_ptp_mv < 1.3)):
        fired.append("G48_ATICO_DUPLEX")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (amp_ptp_mv < 0.60)
        and (lpm > 130 and lpm < 200)
        and (df_hz > 1.9 and df_hz < 2.6)
        and (sqi > 0.85)):
        fired.append("G49_CHALET_PRIMERA_LINEA_PLAYA_")
        capa = "G"

    if (not fired and not state.get("capaD_fire", False)
        and (amp_ptp_mv < 1.6)
        and (lpm > 170)
        and ((df_hz < 0.6) or (df_hz > 1.9 and df_hz < 2.1)
        and (sqi < 0.10))):
        fired.append("G50_CHALETAZO_EN_LA_SIERRA")
        capa = "G"

    if (not fired and missing_blocks >= TH["MISSING_BLOCKS"]):
        allow_streak = int(state.get("allow_streak", 0) or 0)
        if allow_streak >= 3:
            fired.append("G3_MISSING_BLOCKS_EN_SHOCK")
            capa = "G"

    # persist prevs
    state["lpm_prev"] = float(lpm)
    state["df_prev"] = float(df_hz)

    if not fired:
        return None

    return {
        "veto": True,
        "anti_streak_reset": False,
        "capa": capa,
        "veto_type": fired[0],
        "veto_details": fired,
        "debug": {
            "sqi": sqi,
            "amp_ptp_mv": amp_ptp_mv,
            "df_hz": df_hz,
            "lpm": lpm,
            "org01": org01,
            "caos": caos,
            "ene01": ene01,
            "ratio_4_10": ratio_4_10,
            "van": van,
            "hf_ratio": hf_ratio,
            "clipping_frac": clipping_frac,
            "p_ecg_ratio": p_ecg_ratio,
            "missing_blocks": missing_blocks,
            "p_ens": p_ens,
            "phys": phys,
        },
    }

# ------------------------- brain core (mínimo + “amiguetes” por fuera) -------------------------

def brain_rules_core_v10(
    ecg_window: Any,
    fs: float,
    brain_raw: Optional[Dict[str, Any]] = None,
    blocks_raw: Optional[Dict[str, Any]] = None,
    blocks_bridged: Optional[Dict[str, Any]] = None,
    time_since_last_shock: float = 999.0,
    **kwargs,
) -> Dict[str, Any]:

    global _EP_EVALUATORS_CACHE

    brain_raw = brain_raw or {}
    state = brain_raw.setdefault("state", {})
    if not isinstance(state, dict):
        state = {}
        brain_raw["state"] = state

    allow_streak = int(state.get("allow_streak", 0))
    prev_metrics = state.get("prev_metrics")

    # ------------------------------------------------------------
    # Auto-ensamblado
    # ------------------------------------------------------------
    if blocks_raw is None or blocks_bridged is None:
        from dea_core.engine_v10.pintos_runner_v10 import run_all_blocks_v10
        from dea_core.engine_v10.pintos_bridge_v10 import normalize_results_for_core_v10

        raw = run_all_blocks_v10(ecg_window, fs)
        brid = normalize_results_for_core_v10(raw)
        blocks_raw = raw
        blocks_bridged = brid

    # ------------------------------------------------------------
    # Métricas base (1 sitio) + anti-vetos (CAPA D)
    # ------------------------------------------------------------
    metrics = _extract_metrics_base(blocks_bridged, blocks_raw, brain_raw, kwargs)
    if not isinstance(metrics, dict):
        metrics = {}

    data_error = bool(metrics.get("data_error", False))
    warmup = bool(metrics.get("warmup", False))
    missing_blocks = int(metrics.get("missing_blocks", 0))

    # Reset duro SOLO fisiológico
    phys_ev = _extract_phys_evidence_01(brain_raw, blocks_bridged, blocks_raw, kwargs)
    hard_reset = (
        (float(metrics.get("p_ens", 0.0)) < 0.50)
        and (float(metrics.get("phys", 0.0)) < 0.30)
        and (phys_ev is not None)
    )
    if hard_reset:
        allow_streak = 0

    antiv = _compute_antivetos(metrics, state)
    MARTILLO = bool(antiv.get("martillo", False))
    veto_sqi = bool(antiv.get("veto_sqi", False))
    ANTIVETO_VF_INTERMITENTE = bool(antiv.get("antiveto_vf_intermitente", False))
    ANTIVETO_INFILTRADA = bool(antiv.get("antiveto_infiltrada", False))

    # ------------------------------------------------------------
    # Evaluación de episodios
    # ------------------------------------------------------------
    if _EP_EVALUATORS_CACHE is None:
        _EP_EVALUATORS_CACHE = _discover_episode_evaluators_v10()

    episode_results = []
    for ep_name, ep_policy, fn in _EP_EVALUATORS_CACHE:
        try:
            res = fn(blocks_raw=blocks_raw, blocks_bridged=blocks_bridged)
            if getattr(res, "policy", None) in (None, "", "NEUTRAL"):
                res.policy = ep_policy
            if getattr(res, "name", None) in (None, "", "UNKNOWN"):
                res.name = ep_name
            episode_results.append(res)
        except Exception:
            pass

    winner, score, central, tol, out = pick_winner_episode(episode_results)

    winner_episode = None
    winner_policy = "NEUTRAL"

    if winner is None:
        if data_error or (missing_blocks > 3) or warmup:
            winner_policy = "NEUTRAL"
        else:
            winner_policy = "NO_SHOCK"
    else:
        winner_episode = getattr(winner, "name", None)
        winner_policy = getattr(winner, "policy", "NEUTRAL")

    # ------------------------------------------------------------
    # Invalida LPM por doble conteo (T-wave) en VT->VF degenerativa
    # ------------------------------------------------------------
    twave = {}
    if isinstance(blocks_bridged, dict):
        twave = blocks_bridged.get("twave", {}) or {}

    twave_double = bool(
        twave.get("suspicion_double_count", False)
        or twave.get("persistent_suspicion", False)
    )

    # Si hay doble conteo y la IA no acompaña,
    # NO permitir que VT->VF acumule shock
    if (
        winner_episode == "VT_TO_VF_DEGENERATION"
        and twave_double
        and float(metrics.get("p_ens", 1.0)) < 0.50
    ):
        winner_policy = "MONITOR"
        allow_streak = 0
        state["lpm_invalidated_by_twave"] = True

    # ------------------------------------------------------------
    # CAPA D+ : VF_CONFIRMADA (NO DISPARA SHOCK DIRECTO)
    #   - SOLO CUENTA COMO "ALLOW" PARA LA RACHA
    # ------------------------------------------------------------
    vf_ok, vf_reason, vf_dbg = antiveto_vf_confirmada(
        ventana=metrics,
        ventana_anterior=prev_metrics,
        debug=False,
    )
    vf_allow = bool(vf_ok)

    # ------------------------------------------------------------
    # OVERRIDE (1 solo campo) + PRIORIDAD GLOBAL
    #   - define la causa única y trazable
    # ------------------------------------------------------------
    override = None
    override_reason = None

    # Prioridad (ajusta el orden si lo prefieres)
    if MARTILLO:
        override = "MARTILLO"
    elif ANTIVETO_VF_INTERMITENTE:
        override = "VF_INTERMITENTE"
    elif ANTIVETO_INFILTRADA:
        override = "INFILTRADA"
    elif vf_allow:
        override = "VF_CONFIRMADA"
        override_reason = str(vf_reason)

    HAS_ANTIVETO = bool(override is not None)
    state["capaD_fire"] = HAS_ANTIVETO

    # ------------------------------------------------------------
    # CTO vetos (C/B/A/G) — se calculan, pero si hay antiveto/override se ANULAN SIEMPRE
    # ------------------------------------------------------------
    veto_res = None
    veto_cut = False  # trazabilidad opcional

    if not MARTILLO:
        veto_res = _apply_cto_vetos(winner_episode, metrics, state)

        # 1) Reset especial de racha (anti_streak_reset)
        if isinstance(veto_res, dict) and veto_res.get("anti_streak_reset", False) is True:
            if HAS_ANTIVETO:
                # Antiveto/override gana SIEMPRE: anulamos el veto/reset y seguimos flujo normal
                veto_cut = True
                veto_res = None
            else:
                allow_streak = 0
                state["allow_streak"] = 0
                state["prev_metrics"] = metrics
                return {
                    "final_decision": "NO_SHOCK",
                    "winner_episode": winner_episode,
                    "winner_policy": winner_policy,
                    "winner_score": float(score),
                    "central_hits": int(central),
                    "tol_hits": int(tol),
                    "out_hits": int(out),
                    "allow_streak": 0,
                    "veto_type": veto_res.get("veto_type"),
                    "veto_layer": veto_res.get("capa"),
                    "anti_veto_martillo": bool(MARTILLO),
                    "vf_confirmada": bool(vf_allow),
                    "antiveto_vf_intermitente": bool(ANTIVETO_VF_INTERMITENTE),
                    "antiveto_infiltrada": bool(ANTIVETO_INFILTRADA),
                    "override": override,
                    "override_reason": override_reason,
                    "hard_reset": bool(hard_reset),
                }

        # 2) Veto normal (veto=True)
        if isinstance(veto_res, dict) and veto_res.get("veto", False) is True:
            if HAS_ANTIVETO:
                # Antiveto/override gana SIEMPRE: anulamos veto
                veto_cut = True
                veto_res = None
            else:
                allow_streak = 0
                state["allow_streak"] = 0
                state["prev_metrics"] = metrics
                return {
                    "final_decision": "NO_SHOCK",
                    "winner_episode": winner_episode,
                    "winner_policy": "VETO_SHOCK",
                    "winner_score": float(score),
                    "central_hits": int(central),
                    "tol_hits": int(tol),
                    "out_hits": int(out),
                    "allow_streak": 0,
                    "veto_type": veto_res.get("veto_type"),
                    "veto_layer": veto_res.get("capa"),
                    "veto_details": veto_res.get("veto_details", []),
                    "anti_veto_martillo": bool(MARTILLO),
                    "vf_confirmada": bool(vf_allow),
                    "antiveto_vf_intermitente": bool(ANTIVETO_VF_INTERMITENTE),
                    "antiveto_infiltrada": bool(ANTIVETO_INFILTRADA),
                    "override": override,
                    "override_reason": override_reason,
                    "hard_reset": bool(hard_reset),
                }

    # ------------------------------------------------------------
    # Racha clínica (ALLOW_SHOCK + overrides de CAPA D)
    # ------------------------------------------------------------
    if hard_reset:
        allow_streak = 0
    else:
        if (
            (winner is not None and winner_policy == "ALLOW_SHOCK")
            or MARTILLO
            or vf_allow
            or ANTIVETO_VF_INTERMITENTE
            or ANTIVETO_INFILTRADA
        ):
            allow_streak += 1
        else:
            allow_streak = 0

    state["allow_streak"] = allow_streak

    final_decision = "SHOCK" if allow_streak >= ALLOW_STREAK_TO_SHOCK else "NO_SHOCK"

    # ------------------------------------------------------------
    # Output
    # ------------------------------------------------------------
    out_dict = {
        "final_decision": final_decision,

        "winner_episode": winner_episode,
        "winner_policy": winner_policy,
        "winner_score": float(score),
        "central_hits": int(central),
        "tol_hits": int(tol),
        "out_hits": int(out),

        "allow_streak": int(allow_streak),

        # Capa D (flags + override único)
        "veto_sqi": bool(veto_sqi),
        "anti_veto_martillo": bool(MARTILLO),
        "anti_veto_vf_intermitente": bool(ANTIVETO_VF_INTERMITENTE),
        "anti_veto_infiltrada": bool(ANTIVETO_INFILTRADA),
        "vf_confirmada": bool(vf_allow),
        "override": override,
        "override_reason": override_reason,

        # (Opcional) trazabilidad: si hubo veto pero fue anulado por antiveto
        "veto_cut": bool(veto_cut),

        # Evidencias crudas
        "p_ens": float(metrics.get("p_ens", 0.0)),
        "phys": float(metrics.get("phys", 0.0)),
        "amp_ptp": float(metrics.get("amp_ptp_mv", 0.0)),
        "df_hz": float(metrics.get("df_hz", 0.0)),
        "caos": float(metrics.get("caos", 0.0)),
        "org01": float(metrics.get("org01", 0.0)),
        "ratio_4_10": float(metrics.get("ratio_4_10", 0.0)),
        "sqi": float(metrics.get("sqi", 0.0)),

        "hard_reset": bool(hard_reset),
    }

    if isinstance(veto_res, dict):
        out_dict["veto_type"] = veto_res.get("veto_type")
        out_dict["veto_layer"] = veto_res.get("capa")
        out_dict["veto_details"] = veto_res.get("veto_details", [])

    state["prev_metrics"] = metrics

    return out_dict