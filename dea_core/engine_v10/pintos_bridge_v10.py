# dea_core/engine_v10/pintos_bridge_v10.py
from __future__ import annotations

"""
pintos_bridge_v10.py (UNIFIED / METRIC-SAFE)
-------------------------------------------
Normaliza la salida cruda del runner V10 (blocks_raw) a un diccionario
"bridged" estable para el cerebro de reglas (brain_rules_core_v10).

Objetivos:
- Unidades métricas coherentes:
    * df_hz: Hz
    * energia: porcentaje 0..100 (% potencia 4–10 Hz)
    * amplitud: mV (PTP)
    * lpm: latidos/min
- Campos canónicos por bloque:
    {val, score01, flags, confidence, is_valid, is_missing, details}
- MISSING ≠ INVALID:
    * is_missing=True indica "no disponible" (neutral, NO veto por sí mismo).
    * is_valid=False indica "medición inválida" (candidato a veto).
"""

from typing import Dict, Any
import numpy as np


# ---------------------------
# Helpers
# ---------------------------

def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _ensure_path(root: Dict[str, Any], dotted: str) -> Dict[str, Any]:
    cur: Dict[str, Any] = root
    for part in dotted.split("."):
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    return cur


def _set_alias(out: Dict[str, Any], dst_dotted: str, value: Any) -> None:
    if value is None:
        return
    parts = dst_dotted.split(".")
    if not parts:
        return
    leaf = _ensure_path(out, ".".join(parts[:-1])) if len(parts) > 1 else out
    leaf[parts[-1]] = value


def _pick(d: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _f(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _clamp01(x: float) -> float:
    return _clamp(float(x), 0.0, 1.0)


def _score01_from_pm3_or_01(x, default=0.5) -> float:
    v = _f(x, default)
    if 0.0 <= v <= 1.0:
        return _clamp01(v)
    if -3.5 <= v <= 3.5:
        return _clamp01((v + 3.0) / 6.0)
    if 0.0 <= v <= 100.0:
        return _clamp01(v / 100.0)
    return _clamp01(v)


def _score01_from_01_or_100(x: Any) -> float | None:
    """Normaliza scores que pueden venir en 0..1 o 0..100 a 0..1.
    Devuelve None si x es None o no es convertible a float finito.
    """
    if x is None:
        return None
    try:
        v = float(x)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    if v > 1.0:
        v = v / 100.0
    return _clamp01(v)


def _norm_conf_0_100(x: Any, default: float = 0.0) -> float:
    v = _f(x, default)
    if v <= 1.5:
        v *= 100.0
    return _clamp(v, 0.0, 100.0)


def _missing_block(extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "val": 0.0,
        "score01": 0.0,
        "flags": [],
        "confidence": 0.0,
        "is_valid": True,     # neutral
        "is_missing": True,
        "details": {},
    }
    if extra:
        d.update(extra)
    return d


def _set_canonical(name: str, b: Dict[str, Any], *, val: Any, score01: Any) -> Dict[str, Any]:
    out = _as_dict(b).copy()
    out.setdefault("flags", [])
    out.setdefault("details", {})
    out.setdefault("confidence", 0.0)
    out.setdefault("is_valid", True)
    out.setdefault("is_missing", False)
    out["val"] = _f(val, 0.0)
    out["score01"] = _clamp01(_f(score01, 0.0))
    return out


# ---------------------------
# Public
# ---------------------------

def normalize_results_for_core_v10(raw_results: Dict[str, Any]) -> Dict[str, Any]:
    rr = _as_dict(raw_results)

    # ---------------------------
    # RAW RESULTS SCHEMA ALIASES
    # ---------------------------
    # Alias para episodios que esperan:
    #   blocks_raw._base_metrics.amp_ptp_mv
    # pero el runner emite:
    #   blocks_raw._base_metrics.amp.amp_ptp_mv
    try:
        bm = rr.get("_base_metrics")
        if isinstance(bm, dict):
            if "amp_ptp_mv" not in bm:
                amp = bm.get("amp")
                if isinstance(amp, dict) and "amp_ptp_mv" in amp:
                    bm["amp_ptp_mv"] = amp.get("amp_ptp_mv")
    except Exception:
        pass

    out: Dict[str, Any] = {}

    # ---------------------------
    # SQI (incluye p_ecg_ratio + clipping canonical desde _base_metrics.sqi)
    # ---------------------------
    sqi_in = _as_dict(rr.get("sqi"))
    base_sqi = _as_dict(_as_dict(rr.get("_base_metrics")).get("sqi"))

    if sqi_in:
        sqi01 = _clamp01(_f(_pick(sqi_in, "sqi01", "score01", "score", "sqi"), 0.0))

        # p_ecg_ratio en 0..1 (base_metrics si existe)
        p_ecg_ratio01 = _clamp01(_f(_pick(base_sqi, "p_ecg_ratio", default=0.0), 0.0))

        # clipping: aceptar 0..1 o 0..100, normalizar a frac + pct estable
        clip_raw = _pick(base_sqi, "clipping_frac", "clipping", default=0.0)
        clip_frac = _score01_from_01_or_100(clip_raw) or 0.0
        clip_frac = _clamp01(clip_frac)

        out["sqi"] = {
            "val": sqi01,
            "score01": sqi01,

            "p_ecg_ratio": p_ecg_ratio01,

            # Canonical clipping companions
            "clipping_raw": clip_raw,
            "clipping_frac": clip_frac,            # 0..1
           

            "flags": list(_as_dict(sqi_in).get("flags", []) or []),
            "confidence": _norm_conf_0_100(_pick(sqi_in, "confidence", "conf"), 0.0),
            "is_valid": bool(_pick(sqi_in, "is_valid", default=True)),
            "is_missing": bool(_pick(sqi_in, "is_missing", default=False)),
            "details": _as_dict(sqi_in.get("details")),
        }
    else:
        # si no hay sqi block, seguimos siendo neutrales pero exponemos también clipping/p_ecg_ratio en 0
        out["sqi"] = _missing_block({
            "p_ecg_ratio": 0.0,
            "clipping_raw": 0.0,
            "clipping_frac": 0.0,
        })

    # ---------------------------
    # RITMO / LPM + DF_HZ (si viene)
    # ---------------------------
    ritmo_in = _as_dict(rr.get("ritmo")) or _as_dict(rr.get("lpm"))
    lpm_val = _f(_pick(ritmo_in, "lpm", "val"), 0.0)
    df_hz_val = _f(_pick(ritmo_in, "df_hz", "df", "df_val"), np.nan)

    out["ritmo"] = {
        "val": lpm_val,
        "score01": _score01_from_pm3_or_01(
            _pick(ritmo_in, "score01", "score", "score_ritmo", "unit_score", "score_rate", default=0.5)
        ),
        "flags": list(ritmo_in.get("flags", []) or []),
        "confidence": _norm_conf_0_100(_pick(ritmo_in, "confidence", "conf"), 0.0),
        "is_valid": bool(_pick(ritmo_in, "is_valid", default=True)),
        "is_missing": bool(_pick(ritmo_in, "is_missing", default=(not bool(ritmo_in)))),
        "details": _as_dict(ritmo_in.get("details")),
        "lpm": lpm_val,
    }

    # DF_HZ: preferimos ritmo.df_hz; si no, energia.details.context.df_hz
    if not np.isfinite(df_hz_val):
        ene_ctx = _as_dict(_as_dict(_as_dict(rr.get("energia")).get("details")).get("context"))
        df_hz_val = _f(_pick(ene_ctx, "df_hz", "df"), 0.0)

    df_score01 = 0.0
    df_flags = []
    if np.isfinite(df_hz_val):
        if df_hz_val < 2.8:
            df_score01 = 0.0
        elif df_hz_val <= 9.0:
            df_score01 = _clamp01((df_hz_val - 2.8) / (9.0 - 2.8))
        else:
            df_score01 = 0.0
            df_flags.append("DF_HZ_TOO_HIGH_NOISE")
    else:
        df_flags.append("DF_HZ_NOT_FINITE")

    out["df_hz"] = _set_canonical("df_hz", _as_dict(rr.get("df_hz")) or {}, val=df_hz_val, score01=df_score01)
    if df_flags:
        out["df_hz"].setdefault("flags", [])
        out["df_hz"]["flags"].extend(df_flags)

    # Canonical spectral_flatness (0..1) if available in base metrics
    try:
        bm = _as_dict(rr.get("_base_metrics"))
        dfbm = _as_dict(bm.get("df_hz"))
        sf = _pick(dfbm, "spectral_flatness", "spec_flatness", default=None)
        if sf is not None:
            out["df_hz"]["spectral_flatness"] = _clamp01(_f(sf, 0.0))
    except Exception:
        pass

    # ---------------------------
    # ENERGIA: ene_pct en fracción 0..1 (canónico), y ene_pct_pct en % 0..100 (debug)
    # ---------------------------
    ene_in = _as_dict(rr.get("energia")) or _as_dict(rr.get("energy"))
    if ene_in:
        ene_pct_raw = _pick(
            ene_in,
            "ene_pct", "energy_pct", "ene_percent", "energy_percent",
            "pct", "percent", "percentage",
            default=None,
        )
        score_energy = _f(_pick(ene_in, "score_energy", "score", "energy_score"), 0.0)

        if ene_pct_raw is None:
            spec = _as_dict(_as_dict(ene_in.get("details")).get("spec"))
            ratio = _pick(spec, "ratio_4_10", "fv_ratio", "ratio_fv", default=None)
            if ratio is not None:
                ene_pct_raw = ratio

        ene_pct_f = _f(ene_pct_raw, 0.0)
        if ene_pct_f <= 1.5:
            ene_pct = _clamp(ene_pct_f * 100.0, 0.0, 100.0)
            ene_scale = "FRACTION_TO_PCT"
        else:
            ene_pct = _clamp(ene_pct_f, 0.0, 100.0)
            ene_scale = "PCT"

        if abs(score_energy) <= 3.2:
            ene01 = _clamp((score_energy + 3.0) / 6.0, 0.0, 1.0)
            if ene_pct_raw is None:
                ene_pct = _clamp(ene01 * 100.0, 0.0, 100.0)
                ene_scale = "FROM_SCORE_ENERGY"
        else:
            ene01 = _clamp(ene_pct / 100.0, 0.0, 1.0)

        energia = {
            "val": _clamp01(ene_pct / 100.0),
            "score01": ene01,
            "flags": list(ene_in.get("flags", []) or []),
            "confidence": _norm_conf_0_100(_pick(ene_in, "confidence", "conf"), 0.0),
            "is_valid": bool(_pick(ene_in, "is_valid", default=True)),
            "is_missing": bool(_pick(ene_in, "is_missing", default=False)),
            "details": _as_dict(ene_in.get("details")),
            "ene_pct": _clamp01(ene_pct / 100.0),
            "ene_pct_pct": ene_pct,
            "ene01": ene01,
            "ene_scale": ene_scale,
            "score_energy": float(score_energy),
        }
        if ene_scale == "FRACTION_TO_PCT":
            energia.setdefault("flags", []).append("ENERGY_SCALED_FRACTION_TO_PCT")
        out["energia"] = energia
    else:
        out["energia"] = _missing_block({
            "val": 0.0,
            "score01": 0.0,
            "ene_pct": 0.0,
            "ene01": 0.0,
            "ene_scale": "MISSING",
        })

    # ---------------------------
    # CAOS (0..1)
    # ---------------------------
    caos_in = _as_dict(rr.get("caos")) or _as_dict(rr.get("chaos")) or _as_dict(rr.get("instability"))
    if caos_in:
        caos01 = _clamp01(_f(_pick(caos_in, "score01", "caos01", "instability", "val"), 0.0))
        out["caos"] = _set_canonical("caos", caos_in, val=caos01, score01=caos01)
    else:
        out["caos"] = _missing_block()

    # ---------------------------
    # ORGANIZACION
    # ---------------------------
    org_in = _as_dict(rr.get("organizacion")) or _as_dict(rr.get("coh")) or _as_dict(rr.get("coherencia"))
    if org_in:
        details = _as_dict(org_in.get("details"))
        coh01 = None

        if "org01" in details and details.get("org01") is not None:
            coh01 = _clamp01(_f(details.get("org01"), 0.0))
        elif "organization_score" in org_in and org_in.get("organization_score") is not None:
            coh01 = _score01_from_pm3_or_01(_f(org_in.get("organization_score"), 0.0))
        else:
            picked = _pick(org_in, "score01", "coh01", "val", default=None)
            if picked is not None:
                coh01 = _clamp01(_f(picked, 0.0))

        if coh01 is None:
            out["organizacion"] = _missing_block()
        else:
            out["organizacion"] = _set_canonical("organizacion", org_in, val=coh01, score01=coh01)
            out["organizacion"]["coh01"] = coh01
    else:
        out["organizacion"] = _missing_block()

    # ---------------------------
    # AMPLITUD
    # ---------------------------
    amp_in = _as_dict(rr.get("amplitud")) or _as_dict(rr.get("amp"))
    if amp_in:
        amp_val = _f(_pick(amp_in, "amp_ptp_mv", "val", "amp_ptp"), 0.0)
        amp01_raw = _pick(amp_in, "score01", "amp01", "score", default=None)

        if amp01_raw is None:
            if amp_val <= 0.2:
                amp01 = 0.0
            elif amp_val < 0.7:
                amp01 = _clamp01((amp_val - 0.2) / (0.7 - 0.2) * 0.7)
            elif amp_val < 1.2:
                amp01 = _clamp01(0.7 + (amp_val - 0.7) / (1.2 - 0.7) * 0.3)
            else:
                amp01 = 1.0
            amp_flags = ["AMP_SCORE01_DERIVED_FROM_VAL"]
        else:
            amp01 = _clamp01(_f(amp01_raw, 0.0))
            amp_flags = []

        out["amplitud"] = _set_canonical("amplitud", amp_in, val=amp_val, score01=amp01)
        if amp_flags:
            out["amplitud"].setdefault("flags", [])
            out["amplitud"]["flags"].extend(amp_flags)
    else:
        out["amplitud"] = _missing_block()

    # ---------------------------
    # QRS / MORFOLOGIA (passthrough + QRS confidence canonical)
    # ---------------------------
    out["qrs"] = _as_dict(rr.get("qrs")) or _missing_block()
    out["morfologia"] = _as_dict(rr.get("morfologia")) or _missing_block()

    # Canonical: morfologia.details.qrs_confidence_adj (0..1)
    # Preserve raw value (if any) in qrs_confidence_adj_raw for debugging/back-compat.
    try:
        morph = out.get("morfologia")
        if isinstance(morph, dict):
            details = morph.get("details")
            if not isinstance(details, dict):
                details = {}
                morph["details"] = details

            raw_v = details.get("qrs_confidence_adj")
            v01 = _score01_from_01_or_100(raw_v)
            if v01 is not None:
                details["qrs_confidence_adj_raw"] = raw_v
                details["qrs_confidence_adj"] = v01
                details["qrs_confidence_adj_01"] = v01
    except Exception:
        pass

    # ---------------------------
    # RUIDO / IMPEDANCIA: neutral (+ clipping canonical en ruido si viene)
    # ---------------------------
    def _normalize_clipping_frac(v: Any) -> float:
        """
        Normaliza clipping a fracción [0..1].
        Acepta:
          - fracción (0.0025 = 0.25%)
          - porcentaje (3 = 3%, 14 = 14%)
          - lista/tupla de valores (se suman)
        """
        if v is None:
            return 0.0

        vals = v if isinstance(v, (list, tuple)) else [v]
        total = 0.0
        for c in vals:
            if c is None:
                continue
            try:
                c = float(c)
            except Exception:
                continue

            # Si viene en % (1, 3, 14...), pasar a fracción
            if c > 1.0:
                c = c / 100.0

            total += c

        return _clamp01(total)

    noise_in = _as_dict(rr.get("ruido"))
    if noise_in:
        score_noise = _clamp01(_f(_pick(noise_in, "score01", "score_noise", "score"), 0.0))
        out["ruido"] = _set_canonical(
            "ruido",
            noise_in,
            val=_f(_pick(noise_in, "val", default=0.0), 0.0),
            score01=score_noise,
        )

        # Canonical: ruido.clipping_frac (0..1) + preserve raw
        try:
            clip_raw = _pick(noise_in, "clipping_frac", "clipping", default=None)
            clip_frac = _normalize_clipping_frac(clip_raw)
            out["ruido"]["clipping_raw"] = clip_raw
            out["ruido"]["clipping_frac"] = clip_frac
        except Exception:
            pass
    else:
        out["ruido"] = _missing_block({"flags": ["NOISE_MISSING_NEUTRAL"]})

    imp_in = _as_dict(rr.get("impedancia"))
    if imp_in:
        score_imp = _clamp01(_f(_pick(imp_in, "score01", "score_impedance", "score"), 0.0))
        out["impedancia"] = _set_canonical(
            "impedancia",
            imp_in,
            val=_f(_pick(imp_in, "val", default=0.0), 0.0),
            score01=score_imp,
        )
    else:
        out["impedancia"] = _missing_block({"flags": ["IMPEDANCE_MISSING_NEUTRAL"]})

    # RESPIRACION/TWAVE (passthrough neutral)
    out["respiracion"] = _as_dict(rr.get("respiracion")) or _missing_block()
    out["twave"] = _as_dict(rr.get("twave")) or _missing_block()

    # ---------------------------
    # CANONICAL ALIASES (BRIDGED)
    # ---------------------------
    # Exponer alias bajo `ritmo.*` aunque los detalles vivan en `organizacion.details.*`
    org_details = _as_dict(_as_dict(out.get("organizacion")).get("details"))
    _set_alias(out, "ritmo.rr_cv", _pick(org_details, "rr_cv", default=None))
    _set_alias(out, "ritmo.rr_cond_entropy_01", _pick(org_details, "rr_cond_entropy_01", default=None))

    # --- METADATA (obligatorio para pintos_core_v10) ---
    out.setdefault("_metadata", {})
    out["_metadata"].setdefault("bridge_version", "V10_SCORE01")

    return out
