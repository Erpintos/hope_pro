# --- NUEVO BRAIN (APARIENCIA) V10 + CTO VETOS (CAPAS) ---

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import importlib
import pkgutil

MIN_EVIDENCE_HITS = 7
ALLOW_STREAK_TO_SHOCK = 5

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
                # allow attribute-style for objects if ever needed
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

def _ff(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)

def episode_similarity_score(res: Any) -> Tuple[int, int, int, int]:
    """
    Score PONDERADO ENTERO por igualdad:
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


def pick_winner_episode(results: List[Any]) -> Tuple[Optional[Any], int, int, int, int]:
    """
    Winner = episodio con mayor (central+tol) si >= MIN_EVIDENCE_HITS
    Devuelve: winner, score, central, tol, out
    """
    best = None
    best_score = 0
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
        return None, 0, 0, 0, 0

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
    # bloques “de prueba” relevantes (tu lista real)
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
    """
    df_hz puede venir de varios sitios y puede ser 0.0 cuando inválido.
    Tomamos la primera fuente > 0.
    """
    sources = [
        _f(_get(blocks_bridged, "df_hz.val", None), None),
        _f(_get(blocks_bridged, "ritmo.df_hz", None), None),  # por si existiese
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
    # regla tuya: si no hay IA/p_ens => ejecución inválida (abort)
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
    """
    Phys evidence (best-effort). Si no está, devuelve None y NO aplica reset duro.
    """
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


# ------------------------- CTO VETOS (CAPAS) -------------------------

def _is_culpable_episode(winner_episode: Optional[str]) -> bool:
    if not winner_episode:
        return False
    ep = str(winner_episode).upper()
    # ajusta esta whitelist a tus nombres reales
    culpables = {
        "VF_GRUESA",
        "VT_TO_VF_DEGENERATION",
        "TORSADES_POSSIBLE",
        "VF_FINE",
    }
    return ep in culpables


def _apply_cto_vetos(
    winner_episode: Optional[str],
    blocks_bridged: Dict[str, Any],
    blocks_raw: Dict[str, Any],
    brain_raw: Dict[str, Any],
    state: Dict[str, Any],
    kwargs: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    Devuelve dict de veto si dispara, si no None.
    Aplica CAPAS por SQI: C (<0.60) -> B ([0.60,0.90)) -> A (>=0.90) -> G
    """
    if not _is_culpable_episode(winner_episode):
        return None

    # --- métricas base (con tus keys reales) ---
    sqi = _f(_get(blocks_bridged, "sqi.score01", None), _f(_get(blocks_bridged, "sqi.val", None), 0.0)) or 0.0
    amp = _f(_get(blocks_bridged, "amplitud.val", None), _f(_get(blocks_bridged, "amplitud.amp_ptp_mv", None), 0.0)) or 0.0
    amp_ptp_mv = _f(_get(blocks_bridged, "amplitud.amp_ptp_mv", None), amp) or amp

    df_hz = _extract_df_hz(blocks_bridged, blocks_raw, brain_raw)

    # --- DF gate (CORREGIDO): prioriza bridged, raw solo fallback ---
    # Motivo: en I48 bridged.df_hz.is_valid es True pero raw.is_valid_df marca False en muchas ventanas,
    # y tú estás usando df_hz del "mundo bridged". Hay que alinear compuerta con el mismo mundo.
    df_is_valid = _get(blocks_bridged, "df_hz.is_valid", None)
    if df_is_valid is None:
        df_is_valid = _get(blocks_raw, "_base_metrics.df_hz.is_valid_df", None)
    df_is_valid = True if df_is_valid is None else _b(df_is_valid)

    lpm = _f(_get(blocks_bridged, "ritmo.lpm", None), _f(_get(blocks_raw, "_base_metrics.lpm.lpm", None), 0.0)) or 0.0

    # organización: usamos org01 y spec_coherence según tu tabla (fallbacks)
    org01 = _f(_get(blocks_bridged, "organizacion.details.org01", None), _f(_get(blocks_bridged, "organizacion.details.org01_base", None), None))
    if org01 is None:
        org01 = _f(_get(blocks_bridged, "organizacion.organization_score", None), _f(_get(blocks_bridged, "organizacion.val", None), 0.0)) or 0.0

    spec_coh = _f(_get(blocks_bridged, "organizacion.details.spectral.score_spec_coherence", None), _f(_get(blocks_bridged, "organizacion.coh01", None), None))
    if spec_coh is None:
        spec_coh = _f(_get(blocks_bridged, "organizacion.details.spectral.score_spec_coherence", None), 0.0) or 0.0

    caos = _f(_get(blocks_bridged, "caos.val", None), _f(_get(blocks_bridged, "caos.score01", None), 0.0)) or 0.0

    ene01 = _f(_get(blocks_bridged, "energia.ene01", None), _f(_get(blocks_bridged, "energia.val", None), 0.0)) or 0.0
    ratio_4_10 = _f(_get(blocks_bridged, "energia.details.spec.ratio_4_10", None), None)
    if ratio_4_10 is None:
        ratio_4_10 = _f(_get(blocks_raw, "energia.details.spec.ratio_4_10", None), 0.0) or 0.0

    van = _f(_get(blocks_raw, "_base_metrics.instability.van_index", None), 0.0) or 0.0

    hf_ratio = _f(_get(blocks_raw, "_base_metrics.sqi.hf_ratio", None), None)
    if hf_ratio is None:
        hf_ratio = _f(_get(blocks_bridged, "ruido.muscle_noise_ratio", None), 0.0) or 0.0

    baseline_drift = _f(_get(blocks_bridged, "ruido.baseline_wander_mv", None), _f(_get(blocks_raw, "ruido.baseline_wander_mv", None), 0.0)) or 0.0
    transient_count = _f(_get(blocks_bridged, "ruido.transient_count", None), _f(_get(blocks_raw, "ruido.transient_count", None), 0.0)) or 0.0

    tw_susp = _b(_get(blocks_bridged, "twave.suspicion_double_count", False)) or _b(_get(blocks_bridged, "twave.persistent_suspicion", False))

    axis_pattern = _get(blocks_bridged, "morfologia.details.axis_pattern", None)
    qrs_width = _f(_get(blocks_bridged, "morfologia.details.qrs_width_ms", None), None)
    qrs_conf = _f(_get(blocks_bridged, "morfologia.details.qrs_confidence_adj", None), None)
    qrs_valid = _b(_get(blocks_bridged, "morfologia.is_valid", False)) and (qrs_conf is None or qrs_conf >= 0.70)

    rr_cv = _f(_get(blocks_bridged, "ritmo.rr_cv", None), _f(_get(blocks_bridged, "organizacion.details.rr_cv", None), 0.0)) or 0.0

    resp_rpm = _f(_get(blocks_bridged, "respiracion.resp_rpm", None), _f(_get(blocks_raw, "respiracion.resp_rpm", None), 0.0)) or 0.0

    missing_blocks = _count_missing_blocks(blocks_bridged)

    p_ens = _extract_p_ens_or_abort(brain_raw, kwargs)

    phys = _f(_get(brain_raw, "phys_evidence_01", None), None)
    if phys is None:
        phys = _f(_get(blocks_bridged, "core.phys_evidence_01", None), None)

    # ------------------------
    # Normalización anti-vetos (sin None, mismo mundo de paths)
    # ------------------------
    p_ens = _ff(p_ens, 0.0)
    phys  = _ff(phys, 0.0)

    df_hz = _ff(df_hz, 0.0)

    amp_ptp = _f(_get(blocks_bridged, "amplitud.amp_ptp_mv", None), None)
    if amp_ptp is None:
        amp_ptp = _f(_get(blocks_bridged, "amplitud.val", None), 0.0)
    amp_ptp = _ff(amp_ptp, 0.0)

    ratio_4_10 = _ff(ratio_4_10, 0.0)

    org01 = _ff(org01, 0.0)
    caos  = _ff(caos, 0.0)

    # prev para temporal
    lpm_prev = _f(state.get("lpm_prev", None), lpm)
    df_prev = _f(state.get("df_prev", None), df_hz)

    # --- umbrales (micro-ajuste: coherentes con tus columnas) ---
    TH = {
        # gates
        "SQI_C": 0.60,
        "SQI_A": 0.90,
        "SQI_VLOW": 0.10,
        "SQI_LOW": 0.15,

        # capa C
        "AMP_MOV": 3.0,
        "AMP_SAT": 5.0,
        "CAOS_HIGH": 0.50,
        "ORG_LOW": 0.35,
        "ENE_LOW": 0.30,
        "SQI_VLOW": 0.10,
        "ENE_VLOW": 0.10,
        "CLIP_HIGH": 0.20,
        "P_ECG_RATIO_LOW": 0.10,

        # capa B
        "LPM_HIGH": 180,
        "DF_LOW": 2.0,
        "VAN_HIGH": 0.65,
        "RATIO_4_10_LOW": 0.23,
        "IA_HIGH": 0.80,
        "IA_LOW": 0.35,
        "AMP_GIANT": 1.8,
        "DF_GIANT": 2.5,
        "LPM_DELTA": 100,
        "DF_DELTA": 0.5,
        "DF_EMG": 8.0,
        "HF_RATIO_HIGH": 0.60,
        # capa B (añadir SOLO para B2)
        "SQI_B_MIN": 0.60,
        "LPM_B2_MIN": 140,
        "RATIO_4_10_B2_MAX": 0.30,
        "IA_B2_MAX": 0.20,

        # capa A
        "ORG_A": 0.85,
        "CAOS_A_LOW": 0.20,
        "RESP_RPM": 12,
        "DF_FLUTTER": 5.0,
        "QRS_NARROW": 100,
        "QRS_WIDE": 200,

        # estructurales
        "BASELINE_DRIFT": 3.0,
        "MISSING_BLOCKS": 3,
    }

    fired: List[str] = []
    capa = None

    # ---------------- CAPA C ----------------
    if sqi < TH["SQI_C"]:
        # C1: movimiento violento
        if (sqi < TH["SQI_C"] and amp_ptp_mv > TH["AMP_MOV"] and (caos > TH["CAOS_HIGH"] and org01 < TH["ORG_LOW"])):
            fired.append("C1_MOVIMIENTO_VIOLENTO")

        # C2: saturación / desconexión (DURO)
        if (sqi < TH["SQI_VLOW"] and ene01 < TH["ENE_VLOW"] and clipping_pct >= TH["CLIP_HIGH"] and p_ecg_ratio <= TH["P_ECG_RATIO_LOW"]):
            fired.append("C2_SATURACION_O_DESCONEXION")

        # C3: inanición de datos
        if (sqi < TH["SQI_LOW"] and missing_blocks >= TH["MISSING_BLOCKS"]):
            fired.append("C3_INANICION_DATOS")

        # C4: nieve asistolia
        if (caos > 0.60 and amp_ptp_mv < 0.20 and ene01 < TH["ENE_LOW"]):
            fired.append("C4_NIEVE_ASISTOLIA")

        # C5: RCP mecánica (si existe CPR flag, se puede reforzar; de momento físico)
        if (ene01 > 0.80 and amp_ptp_mv > 4.0 and org01 > 0.70):
            fired.append("C5_RCP_MECANICA")

        if fired:
            capa = "C"

    # ---------------- CAPA B ----------------
    if not fired and (TH["SQI_C"] <= sqi < TH["SQI_A"]):

        # B0: patrón I48/QT (IA baja + DF baja + LPM baja + org baja) => VETO DURO
        if (p_ens <= TH["IA_LOW"] and df_hz <= TH["DF_LOW"] and lpm < TH["LPM_B2_MIN"] and org01 < TH["ORG_LOW"] and df_is_valid):
            fired.append("B0_ORG_DF_LPM_IA_BAJA")

        # B1: desacople LPM–DF
        if (
            lpm > TH["LPM_HIGH"]
            and df_hz < TH["DF_LOW"]
            and (org01 > 0.70 or caos < 0.30)
        ):
            fired.append("B1_DESACOPLE_LPM_DF")

        # B2: inestabilidad lenta CORE (Patrón #3)
        if (
            df_hz <= TH["DF_LOW"]
            and lpm >= TH["LPM_B2_MIN"]
            and sqi >= TH["SQI_B_MIN"]
            and ratio_4_10 <= TH["RATIO_4_10_B2_MAX"]
            and p_ens <= TH["IA_B2_MAX"]
            and df_is_valid  # compuerta DF
        ):
            fired.append("B2_INESTABILIDAD_LENTA_CORE")

        # B3: IA alucinando
        if (
            p_ens > TH["IA_HIGH"]
            and sqi < 0.40
            and (ene01 < 0.30 or missing_blocks >= 2)
        ):
            fired.append("B3_IA_ALUCINANDO_EN_SQI_BAJA")

        # B4: pulso del gigante
        if (
            df_hz < TH["DF_GIANT"]
            and amp_ptp_mv > TH["AMP_GIANT"]
            and org01 < 0.40
            and p_ens < 0.70
        ):
            fired.append("B4_PULSO_DEL_GIGANTE")

        # B5: salto cuántico
        if (
            abs(lpm - lpm_prev) > TH["LPM_DELTA"]
            and abs(df_hz - df_prev) < TH["DF_DELTA"]
        ):
            fired.append("B5_SALTO_CUANTICO")

        # B6: EMG / temblor
        if (
            df_hz > TH["DF_EMG"]
            and hf_ratio > TH["HF_RATIO_HIGH"]
            and ene01 < 0.40
        ):
            fired.append("B6_EMG_TEMBLOR")

        # B7: amplitud gigante en VF lenta
        if (
            amp_ptp_mv > 2.0
            and df_hz < TH["DF_LOW"]
            and sqi > 0.70
            and (p_ens < 0.70 or (phys is not None and phys < 0.35))
        ):
            fired.append("B7_AMP_GIGANTE_VF_LENTA")

        # B8: caos sin energía
        if (
            caos > 0.50
            and ene01 < 0.30
        ):
            fired.append("B8_CAOS_SIN_ENERGIA")

        if fired:
            capa = "B"

    # ---------------- CAPA A ----------------
    if not fired and (sqi >= TH["SQI_A"]):
        # A1: polimorfismo organizado falso
        if (org01 > 0.65 and str(axis_pattern).upper() == "POLYMORPHIC" and _b(_get(blocks_raw, "ritmo.ritmo_peligroso", False)) is False):
            fired.append("A1_POLIMORFISMO_ORGANIZADO_FALSO")

        # A2: taquicardia de libro
        if (lpm > 150 and org01 > TH["ORG_A"] and (caos < TH["CAOS_A_LOW"] or _b(_get(blocks_bridged, "organizacion.is_organized", False)))):
            fired.append("A2_TAQUICARDIA_DE_LIBRO")

        # A3: doble conteo T
        if (tw_susp and df_hz < 3.0 and sqi > TH["SQI_A"]):
            fired.append("A3_DOBLE_CONTEO_TWAVE")

        # A4: señal sintética perfecta (si no tienes CV, lo dejamos desactivado sin datos)
        lpm_cv = _f(state.get("lpm_cv_10s", None), None)
        df_cv = _f(state.get("df_cv_10s", None), None)
        if (lpm_cv is not None and df_cv is not None and sqi > 0.98 and lpm_cv < 0.01 and df_cv < 0.01):
            fired.append("A4_SENAL_SINTETICA_PERFECTA")

        # A5: paciente respirando
        if (resp_rpm > TH["RESP_RPM"] and org01 > 0.75 and p_ens > 0.70):
            fired.append("A5_PACIENTE_RESPIRANDO")

        # A6: flutter auricular (solo si QRS es válido)
        if (df_hz > TH["DF_FLUTTER"] and org01 > 0.90 and qrs_valid and qrs_width is not None and qrs_width < TH["QRS_NARROW"]):
            fired.append("A6_FLUTTER_AURICULAR")

        # A7: pacing/marcapasos (solo si QRS válido)
        if (org01 > 0.80 and qrs_valid and qrs_width is not None and qrs_width > TH["QRS_WIDE"] and lpm > 60):
            fired.append("A7_PACING_MARCAPASOS")

        if fired:
            capa = "A"

    # ---------------- CAPA G (estructurales, siempre al final) ----------------
    if not fired:
        # G1: regla oro final (tu veto clínico duro)
        if (sqi > 0.98 and lpm < 100 and org01 > 0.90):
            fired.append("G1_REGLA_ORO_FINAL")
            capa = "G"

        # G3: missing blocks + motor entrando en shock (protección)
        if (not fired and missing_blocks >= TH["MISSING_BLOCKS"]):
            # si estás cerca de shock (streak alto) o episodio ALLOW_SHOCK, prohibimos
            allow_streak = int(state.get("allow_streak", 0))
            if allow_streak >= 3:
                fired.append("G3_MISSING_BLOCKS_EN_SHOCK")
                capa = "G"

    # G2: anti-streak (requiere historial de vetos)
    # (lo aplicamos solo si el motor ya está “confundido” y la IA no acompaña)
    veto_type = fired[0] if fired else None
    if "veto_history" not in state:
        state["veto_history"] = []
    # solo añadimos si hubo veto (para historial de “ruido”)
    if veto_type is not None:
        state["veto_history"].append(veto_type)
        if len(state["veto_history"]) > 5:
            state["veto_history"].pop(0)

    if not fired:
        # incluso si no veto en esta ventana, actualizamos history con None (opcional)
        pass

    # anti-streak: si hay ≥2 tipos distintos en las últimas 5 y p_ens bajo => reset
    real_vetos = [v for v in state.get("veto_history", []) if v]
    if len(real_vetos) >= 2 and len(set(real_vetos)) >= 2 and p_ens < 0.50:
        # NO devuelve veto nuevo; devuelve instrucción de reset
        return {
            "veto": False,
            "anti_streak_reset": True,
            "capa": "G",
            "veto_type": "G2_ANTI_STREAK_RUIDO_CAMBIANTE",
            "veto_details": list(set(real_vetos)),
        }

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
            "sqi": sqi, "amp_ptp_mv": amp_ptp_mv, "df_hz": df_hz, "lpm": lpm,
            "org01": org01, "caos": caos, "ene01": ene01, "ratio_4_10": ratio_4_10,
            "van": van, "hf_ratio": hf_ratio, "baseline_drift": baseline_drift,
            "transient_count": transient_count, "missing_blocks": missing_blocks,
            "tw_susp": tw_susp, "axis_pattern": axis_pattern, "qrs_valid": qrs_valid,
            "qrs_width_ms": qrs_width, "p_ens": p_ens, "rr_cv": rr_cv, "resp_rpm": resp_rpm,
        },
    }


# ------------------------- brain core -------------------------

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
    allow_streak = int(state.get("allow_streak", 0))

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
    # Evidencias base
    # ------------------------------------------------------------
    p_ens = _extract_p_ens_or_abort(brain_raw, kwargs)

    phys = _extract_phys_evidence_01(
        brain_raw, blocks_bridged or {}, blocks_raw or {}, kwargs
    )

    # Reset duro SOLO fisiológico
    hard_reset = (phys is not None) and (p_ens < 0.50) and (phys < 0.30)
    if hard_reset:
        allow_streak = 0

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

    if winner is None:
        winner_episode = None
        winner_policy = "NEUTRAL"
    else:
        winner_episode = getattr(winner, "name", None)
        winner_policy = getattr(winner, "policy", "NEUTRAL")

    # ------------------------------------------------------------
    # Racha clínica BASE
    # ------------------------------------------------------------
    if hard_reset:
        allow_streak = 0
    else:
        if winner is not None and winner_policy == "ALLOW_SHOCK":
            allow_streak += 1
        else:
            allow_streak = 0

    state["allow_streak"] = allow_streak

    # ✅ DECISIÓN FINAL (ESTO TE FALTABA)
    final_decision = "SHOCK" if allow_streak >= ALLOW_STREAK_TO_SHOCK else "NO_SHOCK"

    # ------------------------------------------------------------
    # Extracciones fisiológicas (para debug / capa externa)
    # ------------------------------------------------------------
    df_hz = _extract_df_hz(blocks_bridged, blocks_raw, brain_raw)

    amp_ptp = _f(
        _get(blocks_bridged, "amplitud.amp_ptp_mv", None),
        _get(blocks_bridged, "amplitud.val", None),
    )

    caos = _f(
        _get(blocks_bridged, "caos.score01", None),
        _get(blocks_bridged, "caos.val", None),
    )

    org01 = _f(
        _get(blocks_bridged, "organizacion.details.org01", None),
        _get(blocks_bridged, "organizacion.organization_score", None),
    )

    ratio_4_10 = _f(
        _get(blocks_bridged, "energia.details.spec.ratio_4_10", None),
        _get(blocks_raw, "energia.details.spec.ratio_4_10", None),
    )

    # ------------------------------------------------------------
    # OUTPUT LIMPIO (con final_decision)
    # ------------------------------------------------------------
    return {
        "final_decision": final_decision,

        "winner_episode": winner_episode,
        "winner_policy": winner_policy,
        "winner_score": int(score),
        "central_hits": int(central),
        "tol_hits": int(tol),
        "out_hits": int(out),

        "allow_streak": int(allow_streak),

        # Evidencias crudas
        "p_ens": p_ens,
        "phys": phys,
        "amp_ptp": amp_ptp,
        "df_hz": df_hz,
        "caos": caos,
        "org01": org01,
        "ratio_4_10": ratio_4_10,

        "hard_reset": bool(hard_reset),
    }
